---
title: "自回归生成、Prefill/Decode 与 KV Cache"
date: 2026-12-30T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从自回归生成的两阶段负载出发，推导 KV Cache 的显存公式与数值例子，并解释 TTFT、TPOT 以及 MQA/GQA 的工程意义。"
summary: "自回归推理分成并行的 Prefill 与逐 token 的 Decode 两个阶段；KV Cache 用显存换取重复计算，也把长上下文和高并发变成显存与带宽问题。"
categories: ["Inference & Deployment"]
tags: ["KV Cache", "自回归生成", "Prefill", "Decode", "MQA/GQA"]
series: ["推理与部署"]
weight: 10
ShowToc: true
math: true
---

> 大模型推理的性能问题，几乎都可以追溯到同一个事实：训练时可以并行看见整句话，生成时却只能一个 token 一个 token 地往前挪。本文属于[推理与部署](/topics/inference-deployment/)系列，沿着自回归生成的执行过程，解释 Prefill 与 Decode 的差异、KV Cache 的来历与显存成本，以及它为何成为长上下文和高并发服务的核心瓶颈。相关结构可参考 [Transformer 架构](/topics/transformer-architecture/) 主题。

## 1. 自回归生成：把联合概率拆成条件概率

Decoder-only Transformer 对长度为 \(T\) 的 token 序列 \(x_{1:T}\) 建模：

\[
p_\theta(x_{1:T}) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
\]

训练时，整段序列的每个位置可以同时预测下一个 token，因为正确答案已经在输入里，因果掩码保证位置 \(t\) 只能看到 \(x_{\le t}\)，一次前向就能算出所有位置的损失。推理时没有“正确答案”，只能先输入 prompt 算出下一个 token 的分布，选出一个 token 追加到序列末尾，再把新序列送入模型，如此重复直到结束。由于第 \(t+1\) 步依赖第 \(t\) 步采样出的 token，token 之间无法并行；但每次前向内部对已有位置的计算可以并行，不同请求之间也可以合批。理解这一点，就理解了推理优化的两条主线：减少每步的重复计算，以及提高每次前向的并行度与数据复用。

## 2. Prefill 与 Decode：两种性质不同的负载

把一次请求拆成两个阶段。

**Prefill（预填充）**：把整段 prompt 一次性送入模型。由于因果掩码，每个位置都能并行计算 Q、K、V，并得到各自的注意力输出与第一个 logits。此时矩阵乘的“长度”维度是 prompt 长度，QK^T、PV 以及 MLP 都是较大的矩阵乘矩阵（GEMM），算术强度高，GPU 的计算单元容易吃满，通常表现为 **compute-bound**。Prefill 的耗时主要决定首 token 延迟（TTFT，Time To First Token）；排队时间也计入用户感知的 TTFT。

**Decode（解码）**：拿到第一个 token 后，每一步通常只输入上一个新 token（查询长度 \(q_{\text{len}}=1\)），让它去注意此前所有位置的 K、V。这一步的矩阵乘退化为矩阵乘向量或小矩阵乘（GEMV / skinny GEMM），每读一个权重、每读一份 KV，只做很少的浮点运算。此时瓶颈不在算力，而在把模型权重和历史 KV 从显存搬到计算单元的速度，因此是典型的 **memory-bound**。在连续生成时，系统的输出节奏由每 token 延迟（TPOT，Time Per Output Token）或相邻 token 间隔（ITL，Inter-Token Latency）描述；不同系统对 TPOT 是否包含首 token 的定义略有差异，比较指标时需先对齐口径。

Prefill 与 Decode 的负载差异解释了很多工程现象：长 prompt 的瓶颈像“训练前向”，长输出或高并发的瓶颈像“反复搬运权重和 KV”。把 Decode 的多个请求合批，可以让一次权重读取服务多个序列，从而提高吞吐，但 batch 增大会增加 KV 显存占用和调度压力。后面的[连续批处理与 vLLM](/posts/inference-pagedattention-vllm/)正是围绕这一点设计的。

## 3. KV Cache：为什么只算新 token 就够了

先看没有缓存会发生什么。生成到第 \(t\) 步时，输入是 \(x_{1:t}\)，模型会重新为所有位置计算 K、V。自注意力对位置 \(i\) 的输出只依赖第 \(i\) 个查询和位置 \(1..i\) 的 K/V；而这些 K、V 只由对应位置的输入和该层参数决定，不会因为后面追加 token 而改变。于是每一步都重算前缀的 K、V，是纯粹的重复劳动。

KV Cache 的做法很直接：在每个 Transformer 层中，为已经处理过的每个位置保存该层的 K 和 V。Prefill 阶段把所有 prompt 位置的 K、V 写入缓存；Decode 阶段只计算新 token 的 q、k、v，把新的 k、v 追加到缓存，然后用 q 与整个缓存的 K、V 做注意力。这样，Decode 每步的注意力计算量从与历史长度平方相关，降为与历史长度线性相关；总生成复杂度从反复重算的三次方级，降为二次方级加上每个 token 的固定网络计算。

代价是显存：缓存大小随层数、序列长度、并发数和 KV 头数线性增长，并随生成过程持续增加。另外，Decode 每步都要把整份 KV 缓存读一遍，所以它既占容量，也吃显存带宽。KV Cache 不是“更快的注意力”，而是用显存和带宽换掉重复计算。

## 4. KV Cache 的显存公式与算例

设层数为 \(L\)，并发序列数为 \(B\)，每个头的维度为 \(d_h\)，每层每个 token 的 KV 头数为 \(H_{\text{kv}}\)，当前缓存的 token 数为 \(S\)，缓存 dtype 的字节数为 \(b\)。KV Cache 的总字节数为：

\[
M_{\text{KV}} = 2 \times L \times B \times H_{\text{kv}} \times S \times d_h \times b
\]

各符号的维度含义：\(L\) 层；每层 K、V 各一份，因此有因子 2；\(B\) 条并发序列；每条序列当前缓存 \(S\) 个 token（prompt 加已生成）；\(H_{\text{kv}}\) 是 KV 头数；\(d_h\) 是每个头的通道数；\(b\) 是元素字节数（FP16/BF16 为 2，FP8/INT8 为 1）。在多头注意力（MHA）中 \(H_{\text{kv}}=H\)，即等于查询头数；在多头查询注意力（MQA）中所有查询头共享一组 K/V，\(H_{\text{kv}}=1\)；在分组查询注意力（GQA）中查询头被分成若干组，每组共享一组 K/V，\(H_{\text{kv}}\) 等于组数。因此 GQA/MQA 直接按比例缩小公式中的 \(H_{\text{kv}}\)，也就按比例缩小缓存容量和 Decode 的 KV 读取量。

带入具体数字。假设一个 32 层、32 个查询头、\(d_h=128\) 的 MHA 模型，使用 FP16 缓存（\(b=2\)），单条序列 \(S=4096\)：

\[
M_{\text{KV}} = 2 \times 32 \times 1 \times 32 \times 4096 \times 128 \times 2 = 2\,\text{GiB}
\]

也就是每个 token 约 0.5 MiB，4096 个 token 就是 2 GiB。若同样 32 层、\(d_h=128\)，但采用 8 个 KV 头的 GQA，则单序列同样长度只需 512 MiB，约为原来的四分之一。再把并发 \(B\) 提到 32：MHA 的 KV 缓存需要 64 GiB，这还没有计入模型权重（一个 7B 模型 FP16 权重约 14 GB）和激活值，80 GB 显存的 GPU 也会非常紧张；而 8 头 GQA 在同样并发下是 16 GiB，就从容得多。这个算例说明了三件事：长上下文会把 KV 显存推到与权重同一量级；高并发下 KV 往往先于权重成为限制 batch 的因素；KV 头数、缓存精度和序列长度都是可以直接在公式上做取舍的旋钮。

## 5. 一个最小的 PyTorch 缓存实现

下面用一个简化的单层自注意力展示缓存如何接入。代码只处理“整段 prefill”或“逐 token decode”两种情形；真实框架还会预分配缓存、处理多头并行和变长 batch，不会在每步用 `torch.cat` 重新拷贝历史。

```python
import torch
import torch.nn.functional as F

class CachedSelfAttention(torch.nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = torch.nn.Linear(d_model, 3 * d_model)
        self.proj = torch.nn.Linear(d_model, d_model)

    def forward(self, x, cache=None):
        # x: (B, T, D)；cache: None 或 (K, V)，形状均为 (B, H, S, d_head)
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (
            t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            for t in (q, k, v)
        )
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)  # 新 K 接在历史 K 后面
            v = torch.cat((cache[1], v), dim=2)
        assert cache is None or T == 1, "示意：decode 每次只追加一个 token"
        out = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.proj(out), (k, v)
```

Prefill 时传入 `cache=None`、\(T>1\)，启用因果掩码并返回包含全部 prompt 的 K/V；之后每次传入长度为 1 的新 token 和上一轮缓存，关闭因果掩码（查询只有一个位置，本来也只能看到全部历史），再把返回的新缓存继续传下去。这个例子对应的正是[自回归生成与采样](/posts/inference-sampling-decoding/)中的逐步解码循环。

## 6. 工程影响、指标与边界

把上面的分析落到推理系统，可以整理出几条常用结论。

- **显存容量决定能同时服务多少请求，显存带宽决定 Decode 能跑多快。** 权重和 KV 都要在每步从 HBM 读取；batch 变大能摊薄权重读取，但 KV 读取量和容量随 batch 线性增长，最终仍受显存限制。
- **用指标定位问题。** TTFT 高通常先看 prompt 长度、Prefill 计算和排队；TPOT/ITL 高则看 Decode 的显存带宽、batch 大小、KV 读取量和调度抖动。只报“平均 tokens/s”容易掩盖首 token 等待或尾部延迟。
- **KV 显存优化有多个层次。** 结构上可用 MQA/GQA 或跨层共享减少 KV 头；数值上可用 FP8/INT8 缓存降低 \(b\)；管理上可用分页、前缀共享和抢占来控制碎片与冗余，这也是 [PagedAttention](/posts/inference-pagedattention-vllm/) 的出发点；算法上则可用 [FlashAttention](/posts/inference-flashattention/) 减少注意力本身的中间显存与 HBM 读写，但它并不消除 KV Cache。若要在资源更紧的端侧运行，还需要结合[量化](/posts/inference-quantization/)与[边缘部署](/posts/inference-deployment-edge/)的约束一起考虑。

最后需要强调，KV Cache 只缓存推理过程中确定的 K/V，不改变模型输出；它也不会减少 prefill 的计算量，prefill 的注意力计算量仍然是长度平方级（除非采用分块、稀疏等注意力算法）。理解 Prefill/Decode 的分工和 KV 的显存公式，是后续讨论批处理、分页、量化和并行策略的共同基础。

## 参考资料

1. Vaswani et al. "Attention Is All You Need." NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
2. Shazeer, N. "Fast Transformer Decoding: One Write-Head is All You Need." 2019. [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
3. Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
4. Pope et al. "Efficiently Scaling Transformer Inference." 2022. [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
