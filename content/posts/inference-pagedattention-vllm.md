---
title: "PagedAttention、Continuous Batching 与 vLLM"
date: 2027-01-01T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "解释 LLM 服务中 KV Cache 的内存碎片问题，以及 PagedAttention 如何用分页与 block table 管理 KV、Continuous Batching 如何按迭代调度请求，并讨论 vLLM 的设计与局限。"
summary: "推理服务的瓶颈常常不是模型算不动，而是 KV Cache 浪费和批处理静态等待。本文用页表类比讲清 PagedAttention 的分块映射、写时复制与前缀共享，再结合 Continuous Batching 说明 vLLM 为什么能显著提升吞吐。"
categories: ["Inference & Deployment"]
tags: ["PagedAttention", "vLLM", "Continuous Batching", "KV Cache", "推理服务"]
series: ["推理与部署"]
weight: 50
ShowToc: true
math: true
---

大语言模型推理与训练有一个根本区别：请求的输出长度事先未知，而且每个请求在每个解码步只生成一个 token。为了让 GPU 保持忙碌，服务系统会把多个请求放在同一个 batch 里；但 batch 中的序列长度不同，有的请求可能生成 10 个 token 就结束，有的要生成上千个 token。与此同时，每个请求的历史 Key/Value 必须保存在显存中，即 KV Cache。**显存碎片与批处理调度**因此成为 LLM Serving 的两个核心问题。

vLLM 的核心贡献是 **PagedAttention**，它借鉴操作系统虚拟内存的分页思想管理 KV Cache；再配合 **Continuous Batching（连续批处理）** 在每次迭代动态调整 batch，让显存利用率和 GPU 利用率同时提高。要理解 vLLM 为什么快，需要先理解它解决的不是模型计算本身，而是“如何摆放和调度 KV Cache”。

## 1. KV Cache 的内存浪费

回顾 KV Cache 的显存公式：层数 \(L\)、每个 token 的 KV 头数 \(H_{\text{kv}}\)、头维度 \(d_h\)、序列长度 \(S\)、批大小 \(B\)、每元素字节数 \(b\)，则

\[
M_{\text{KV}}=2\times L\times B\times H_{\text{kv}}\times S\times d_h\times b.
\]

对一个 32 层、8 个 KV 头、\(d_h=128\)、FP16 的模型，每个 token 的 KV 占用约为

\[
2\times 32\times 8\times 128\times 2 = 131{,}072\ \text{bytes},
\]

即每个 token 约 128 KiB。一个 4096 token 的请求就需要约 512 MiB 的 KV Cache。如果服务同时处理 32 个这样的请求，KV Cache 会超过 16 GiB，这还没有计算模型权重和临时激活。

传统实现通常为每个请求预留一段连续显存，大小按最大可能序列长度（例如 `max_seq_len`）计算，或者按当前形状动态扩容。前者的问题是：请求实际只生成 100 个 token，却占着 4096 个 token 的空间，造成巨大的**内部碎片**；后者的问题是多请求并发时频繁申请/释放不同大小的连续块，容易产生**外部碎片**，而且扩容时可能需要拷贝旧 KV。vLLM 论文指出，在部分工作负载下，现有系统会因碎片和过度预留浪费大量 KV Cache 显存（论文报告可达 60%–80%），从而限制了可同时服务的请求数。

## 2. PagedAttention：把 KV Cache 分成页

PagedAttention 把每个序列的 KV Cache 切成长度为 \(B_{\text{block}}\) 个 token 的**逻辑块（logical block）**，这些逻辑块并不要求对应连续的物理显存；系统在显存池中按需分配固定大小的**物理块（physical block）**。每个请求维护一张 **block table（块表）**，记录“第 \(i\) 个逻辑块存放在哪个物理块中”。

这几乎就是操作系统页表的翻版：

- 逻辑块对应用户进程看到的连续虚拟页；
- 物理块对应真正的物理页帧；
- block table 对应页表；
- 注意力 kernel 在读取某个位置的 K/V 时，先查表找到物理块，再在该块内按偏移取数据。

由于物理块可以离散分布，系统不需要为每个请求预留一段连续的超大空间，而是需要多少分配多少。一个长度为 \(S\) 的序列需要的物理块数为

\[
\left\lceil \frac{S}{B_{\text{block}}} \right\rceil.
\]

最后一块可能没有填满，因此每个序列最多浪费 \(B_{\text{block}}-1\) 个 token 的槽位，这部分内部碎片很小；外部碎片则被消除或大幅降低。注意力计算时，kernel 不再假设 K/V 在显存中连续，而是根据 block table 逐块 gather 后完成注意力。这种按块访问的 kernel 正是 PagedAttention 的工程难点之一，也是 vLLM 能在 GPU 上获得实际加速的前提。

## 3. 共享、写时复制与前缀缓存

分页不仅节省空间，还使得多个序列可以**共享同一批物理块**。例如：

- **并行采样（parallel sampling）**：同一个 prompt 需要生成多条候选回答。它们的 prompt KV 完全相同，可以共享 prompt 对应的物理块；当不同候选开始生成不同 token 时，再为新 token 分配新的块。
- **Beam Search**：多个 beam 共享公共前缀，在分叉处只需要为差异部分分配新块。
- **Prefix Caching**：不同请求如果有相同的系统提示或长文档前缀，可以复用已经计算好的前缀 KV，避免重复 Prefill。

共享的物理块需要维护引用计数（reference count）。当某个序列要写入共享块时，系统执行 **copy-on-write（写时复制）**：先分配一个新块，把旧内容复制过去，再把该序列的逻辑块指向新块。这样既避免了提前复制，又保证了各序列之间互不干扰。前缀缓存则需要通过哈希（常见做法是对块内 token 序列与前缀信息做哈希）来识别可复用的块，并处理碰撞与淘汰。

## 4. Continuous Batching：每个解码步都能换人

仅有 PagedAttention 还不够。传统静态 batching 会把一组请求凑齐后一起执行，直到这一批中**最长的请求**生成完才释放整个 batch；短请求结束后仍占着位置，新请求也无法插队，导致 GPU 算力浪费。

**Continuous Batching**（也叫 iteration-level batching）把调度粒度从“整个请求”细化到“一次前向迭代”：在每个解码步结束后，调度器移除已经生成 EOS 或达到长度上限的请求，并把等待队列中的新请求加入下一轮 batch。这样：

- 短请求结束后立即释放 KV 块和 batch 槽位，不拖累其他请求；
- 新请求不必等当前 batch 全部结束；
- 每个迭代都尽量把 GPU 填满，提高权重读取的复用率和总体吞吐。

在 vLLM 中，Prefill（处理新请求的 prompt）与 Decode（已开始生成请求的下一步）可以混合调度；调度器根据 KV Cache 剩余空间、请求优先级、等待时间与最大并发数等条件选择下一批要运行的序列。当显存不足时，可能需要抢占某些请求（preemption），把它们的 KV 换出到 CPU 内存，或丢弃后重新 Prefill。选择合适的调度策略需要在吞吐、首 token 延迟（TTFT）与每 token 延迟（TPOT）之间权衡。

## 5. 一个简化的分块分配示意

下面的伪代码展示 block table 的基本思想，省略了真实系统中复杂的锁、引用计数、GPU kernel 与调度细节：

```python
class BlockManager:
    def __init__(self, num_blocks, block_size=16):
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))
        self.block_table = {}      # request_id -> [physical_block, ...]
        self.ref_count = [0] * num_blocks

    def allocate(self, request_id, num_tokens):
        need = (num_tokens + self.block_size - 1) // self.block_size
        table = self.block_table.setdefault(request_id, [])
        while len(table) < need:
            block = self.free_blocks.pop()
            table.append(block)
            self.ref_count[block] = 1
        return table

    def free_request(self, request_id):
        for block in self.block_table.pop(request_id, []):
            self.ref_count[block] -= 1
            if self.ref_count[block] == 0:
                self.free_blocks.append(block)
```

真实 vLLM 的 block 还会记录每个逻辑块内实际写入了多少个 token（用于计算注意力范围和前缀哈希），并对并行采样使用引用计数与写时复制。上面的代码仅用于说明“逻辑块到物理块的映射”这一核心概念。

## 6. vLLM 的工程组成与效果

vLLM 不只是一个 attention kernel，而是一套完整的推理服务系统，主要包括：

- **PagedAttention kernel**：按 block table 读取 K/V，支持 Prefill 与 Decode；
- **KV Cache 管理器与调度器**：按需分配物理块、共享前缀、处理抢占；
- **Continuous Batching 执行引擎**：将 Prefill 与 Decode 请求组织成迭代级 batch；
- **模型执行与并行**：支持 Hugging Face 权重格式、张量并行、流水线并行等；
- **服务接口**：提供离线批量推理与在线 OpenAI 兼容 API 等（具体功能随版本演进，以官方文档为准）。

在论文的评测中，vLLM 相比当时的 FasterTransformer、Orca 等系统，在相同延迟约束下实现了数倍吞吐提升（论文摘要报告 2–4 倍，具体数值取决于模型、硬件与请求负载）。在工程实践中，收益主要来自两个方面：PagedAttention 让同样显存能容纳更多并发请求；Continuous Batching 让 GPU 在每个解码步都更接近满载。

## 7. 局限与选型注意

PagedAttention 并没有减少单个请求的计算量，也不是模型加速的万能药。它的收益高度依赖工作负载：当并发很低或请求长度很短时，分页的管理开销可能不明显；当请求非常长、KV Cache 成为唯一瓶颈时，收益最突出。块大小 \(B_{\text{block}}\) 也是权衡：块太小会增加 block table 与 kernel 的间接寻址开销，块太大则增加最后一个块内部的浪费。vLLM 的默认值随版本变化，部署时应结合序列长度分布测试。

此外，Continuous Batching 关注吞吐，可能增加单个请求的排队延迟；调度策略需要根据 SLA 调整。前缀缓存虽然能省去重复 Prefill，但会占用额外显存并需要淘汰策略，缓存命中率受请求内容影响。最后，vLLM 迭代很快，具体支持哪些模型、量化格式、后端与并行特性，应以对应版本的官方文档为准，而不是把某篇论文的配置当作永久事实。

## 参考资料

1. Kwon, W. et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023. arXiv:2309.06180. https://arxiv.org/abs/2309.06180
2. Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. *ORCA: A Distributed Serving System for Transformer-Based Generative Models*. OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/yu
3. vLLM 官方文档. https://docs.vllm.ai/
4. vLLM 官方仓库. https://github.com/vllm-project/vllm
