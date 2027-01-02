---
title: "MQA 与 GQA：注意力中的 KV 共享"
date: 2026-12-28T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "对比多头注意力、多查询注意力与分组查询注意力，推导 KV Cache 显存公式并结合 Llama、PaLM、Mistral 等模型给出数值例子和 PyTorch 实现。"
summary: "解释 MQA 让所有查询头共享一组 K/V、GQA 将查询头分组共享 K/V 的设计，量化它们对 KV Cache 容量与带宽的收益，并展示 repeat_interleave/reshape 的代码实现和真实模型应用。"
categories: ["Transformer Architecture"]
tags: ["MQA", "GQA", "KV Cache", "注意力机制", "大语言模型"]
series: ["Transformer 架构"]
weight: 40
ShowToc: true
math: true
---

自回归推理时，模型会把历史 token 的 Key 和 Value 缓存下来，避免每一步重复计算，这就是 **KV Cache**。它显著降低了计算量，却把显存和显存带宽压力推到了前台：上下文越长、批越大，缓存就越大。MQA（Multi-Query Attention）和 GQA（Grouped-Query Attention）通过让多个 Query 头共享 K/V 头来缓解这一问题。本文先回顾标准注意力的缓存开销，再推导两种共享方案的收益；注意力基础可参考 [Self-Attention](/posts/transformer-self-attention/)。

## 1. 标准多头注意力的 KV Cache

设模型有 \(L\) 层，查询头数为 \(h\)，每个头的维度为 \(d_h\)，序列长度为 \(S\)，批量大小为 \(B\)。在标准 **MHA**（Multi-Head Attention）中，每个查询头都有自己独立的 Key 头和 Value 头。一层中单个样本的 K 缓存形状为 \([h,S,d_h]\)，V 缓存同样如此；推理时需要保存全部 \(L\) 层的 K 和 V。

设每个缓存元素占 \(b\) 字节，半精度浮点通常取 \(b=2\)，则整个批次的 KV Cache 大小为

\[
M_{\mathrm{KV}}
=2\times B\times L\times S\times h_{\mathrm{kv}}\times d_h\times b.
\]

系数 2 来自 K 和 V 两份缓存；\(h_{\mathrm{kv}}\) 是 KV 头数。对 MHA，\(h_{\mathrm{kv}}=h\)。解码每生成一个 token，每一层都要把历史 K/V 从显存读入计算单元，因此缓存不仅占容量，还消耗带宽。批处理和长上下文会线性放大 \(M_{\mathrm{KV}}\)，这正是 MQA 与 GQA 要解决的问题。

## 2. MQA：所有查询头共享一组 K/V

**Multi-Query Attention** 由 Shazeer 在 2019 年提出。它保留 \(h\) 个 Query 头，让所有 Query 头共享同一组 Key 和 Value 头，即

\[
h_{\mathrm{kv}}=1.
\]

也就是说，Key 和 Value 的投影矩阵不再是 \(d_{\text{model}}\times h d_h\)，而是 \(d_{\text{model}}\times d_h\)。推理时每个查询头用自己的 Query 与这组共享的 K/V 计算注意力，最后照常拼接各头输出并乘 \(W_O\)。因此注意力的打分矩阵形状仍为 \([h,S,S]\)，输出仍为 \([h,S,d_h]\)，只是读取的 K/V 从 \(h\) 份变成 1 份。

收益非常直接：忽略其他项，KV Cache 缩小为原来的 \(1/h\)，KV 投影的参数量和计算量也相应下降。代价是不同 Query 头无法再拥有各自独立的 Key 表示和 Value 内容，注意力的表达能力受限；实践中 MQA 可能带来一定的质量下降或训练稳定性问题，通常需要合理调参。Shazeer 的工作表明 MQA 能大幅加速增量解码；PaLM 等模型也采用了 MQA。

## 3. GQA：分组共享的折中

**Grouped-Query Attention** 由 Ainslie 等人在 2023 年系统化提出。它把 \(h\) 个 Query 头分成 \(g\) 组，每组包含 \(r=h/g\) 个 Query 头，并共享一组 K/V 头。因此

\[
h_{\mathrm{kv}}=g,\qquad r=\frac{h}{g},\qquad 1\le g\le h.
\]

当 \(g=h\) 时每组只有一个 Query 头，GQA 退化为标准 MHA；当 \(g=1\) 时所有头共享一组 K/V，退化为 MQA。第 \(g_i\) 组内的 \(r\) 个 Query 头使用同一对 \(K_i,V_i\)：

\[
\operatorname{head}_{i,j}
=\operatorname{Attention}\left(Q_{i,j},K_i,V_i\right),
\quad j=1,\dots,r.
\]

拼接全部 \(h\) 个头的输出再乘 \(W_O\)，整体结构与 MHA 相同。KV Cache 变成

\[
M_{\mathrm{KV}}^{\mathrm{GQA}}
=2\times B\times L\times S\times g\times d_h\times b,
\]

相对于 MHA 缩小为 \(g/h=1/r\)。K/V 投影的参数量也降为原来的 \(g/h\)。一个常见的例子是 \(h=32\)、\(g=8\)：每 4 个 Query 头共享一组 K/V，缓存和 K/V 投影都缩小为原来的四分之一。

Ainslie 等人的实验还给出一个很实用的结论：可以从已有的 MHA 检查点“上训练”成 GQA，只需继续使用原预训练约 5% 的计算量，就能在质量接近 MHA 的同时获得接近 MQA 的推理速度。这降低了从成熟 MHA 模型迁移到 GQA 的成本，也是 GQA 被广泛采用的重要原因。

## 4. 数量级：公式与真实配置

先看一个便于口算的例子。取 \(L=32\)、\(h=32\)、\(d_h=128\)、\(S=4096\)、\(B=1\)、\(b=2\) 字节（FP16/BF16），并令 \(1\ \mathrm{GiB}=2^{30}\) 字节：

| 方案 | KV 头数 \(h_{\mathrm{kv}}\) | KV Cache | 相对 MHA |
| --- | --- | --- | --- |
| MHA | 32 | 2 GiB | 1 |
| GQA（8 组） | 8 | 512 MiB | \(1/4\) |
| MQA | 1 | 64 MiB | \(1/32\) |

计算过程为 \(2\times 1\times 32\times 4096\times 32\times 128\times 2=2{,}147{,}483{,}648\) 字节。若把批大小提高到 \(B=8\)，三者分别变为 16 GiB、4 GiB 和 512 MiB；若把上下文从 4K 扩到 32K，缓存再乘 8。可见在服务端批量推理和长上下文场景中，节省的显存非常可观。

再看一个公开模型规格。Llama 2 70B 有 80 层、64 个查询头，每个头 128 维，并采用 8 个 KV 头的 GQA。把它代入 \(B=1\)、\(S=4096\)、\(b=2\)：

\[
M_{\mathrm{KV}}^{\mathrm{Llama\,2\,70B}}
=2\times 1\times 80\times 4096\times 8\times 128\times 2
=1.25\ \mathrm{GiB}.
\]

平均每个 token 约占 \(320\ \mathrm{KiB}\)。作为对照，如果同样配置的 80 层模型仍使用 64 个 KV 头，缓存会达到 10 GiB，平均每个 token 约 2.5 MiB。也就是说，GQA 让这个例子中的 KV Cache 缩小了 8 倍，单条 4K 序列就能省出 8.75 GiB 显存。

需要强调的是，GQA 减少的是 KV 侧缓存与读取，并不会把 Query 头数和注意力打分矩阵的大小按同样比例缩小；它主要缓解推理阶段的显存容量与带宽瓶颈。训练阶段仍然要计算全部 \(h\) 个头的注意力，收益主要体现在 K/V 投影更小以及推理服务成本更低。关于推理系统层面的缓存管理，可参阅 [推理部署专题](/topics/inference-deployment/)。

## 5. PyTorch 示意

实现 GQA 的关键是：缓存中只保存 \([B,g,S,d_h]\) 的 K/V，计算注意力前再把它们按组扩展成 \(h\) 个头。下面用 `expand + reshape` 完成分组重复，并注明等价的 `repeat_interleave` 写法；为突出结构，省略了 RoPE、dropout 等细节。

```python
import math
import torch
import torch.nn as nn

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.h = n_heads
        self.g = n_kv_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(
            d_model, 2 * n_kv_heads * self.d_head, bias=False
        )
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        q = self.q_proj(x).view(B, S, self.h, self.d_head).transpose(1, 2)
        # q: [B, h, S, d_head]

        kv = self.kv_proj(x).view(B, S, 2, self.g, self.d_head)
        kv = kv.permute(2, 0, 3, 1, 4)          # [2, B, g, S, d_head]
        k, v = kv[0], kv[1]                    # 各 [B, g, S, d_head]

        r = self.h // self.g
        # 每个 KV 头连续复制 r 次，对应 r 个查询头共享它
        k = (k[:, :, None, :, :]
             .expand(B, self.g, r, S, self.d_head)
             .reshape(B, self.h, S, self.d_head))
        v = (v[:, :, None, :, :]
             .expand(B, self.g, r, S, self.d_head)
             .reshape(B, self.h, S, self.d_head))
        # 等价写法：k = k.repeat_interleave(r, dim=1)，v 同理

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # [B,h,S,S]
        causal = torch.triu(
            torch.ones(S, S, dtype=torch.bool, device=x.device), diagonal=1
        )
        weights = scores.masked_fill(causal, float("-inf")).softmax(dim=-1)
        y = (weights @ v).transpose(1, 2).contiguous().view(B, S, D)
        return self.o_proj(y)
```

`q_proj` 仍输出 \(h d_h=d_{\text{model}}\) 维，`kv_proj` 只输出 \(2g d_h\) 维，一眼就能看出 K/V 投影的压缩。实际实现中，RoPE 应在扩展前分别作用于 Q 和 K；扩展只是逻辑上的复制，缓存里保存的始终是未扩展的 \(g\) 个头。高性能内核还可以在计算时直接按组索引 K/V，避免临时复制带来的显存写入。

## 6. 质量、速度与真实模型的选择

三种方案的取舍可以概括为：MHA 给每个 Query 头独立的 K/V，表达最灵活但缓存最大；MQA 把 K/V 压到一组，缓存最小、带宽最省，但共享最激进；GQA 用可调的组数 \(g\) 在两者之间取平衡。GQA 的组数越少，缓存越小，但 K/V 的表达容量也越小。质量是否下降取决于模型规模、训练目标和数据，不能简单断言组数越少越好。

真实模型的选择也体现了这一权衡：

- **PaLM**：采用 MQA，用共享 K/V 降低自回归解码的带宽开销。
- **Llama 2**：7B 与 13B 使用标准 MHA，70B 使用 8 个 KV 头的 GQA；Llama 2 论文指出 GQA 在大模型上兼顾质量与推理效率。
- **Llama 3**：8B、70B 与 405B 均采用 GQA，其中 8B 为 32 个查询头配 8 个 KV 头，70B 为 64 个查询头配 8 个 KV 头。
- **Mistral 7B**：采用 32 个查询头、8 个 KV 头的 GQA，以较小参数量支持更高效的推理。

可以看到，GQA 已经成为当代开源 LLM 的常见默认选项：它不需要牺牲 Query 头数，又能把 KV Cache 控制在一个数量级之内。若继续追求更小的缓存，可以在 GQA 基础上结合量化 KV Cache、跨层共享或滑动窗口注意力；若更看重每个头独立建模，则仍可选择 MHA。设计时应以目标硬件上的显存容量、吞吐、首 token 延迟和生成质量联合评估，而不是只比较“缓存小了多少倍”。

## 参考资料

1. Noam Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need*. 2019. [https://arxiv.org/abs/1911.02150](https://arxiv.org/abs/1911.02150)
2. Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. 2023. [https://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)
3. Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, et al. *PaLM: Scaling Language Modeling with Pathways*. 2022. [https://arxiv.org/abs/2204.02311](https://arxiv.org/abs/2204.02311)
4. Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023. [https://arxiv.org/abs/2307.09288](https://arxiv.org/abs/2307.09288)
5. Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, et al. *Mistral 7B*. 2023. [https://arxiv.org/abs/2310.06825](https://arxiv.org/abs/2310.06825)
6. Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, et al. *The Llama 3 Herd of Models*. 2024. [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)
