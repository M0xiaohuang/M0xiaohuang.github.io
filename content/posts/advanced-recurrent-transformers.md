---
title: "Recurrent Transformer：从 Transformer-XL 到线性递归模型"
date: 2027-01-02T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "梳理把递归状态引入序列建模的几条路线：Transformer-XL 的段级递归与相对位置编码、Compressive Transformer 的记忆压缩、线性注意力的状态递推，以及 RWKV、RetNet、Griffin 等线性递归/混合架构的取舍。"
summary: "标准 Transformer 的上下文受窗口限制，推理时 KV Cache 随长度增长。本文解释 Transformer-XL 如何用段级递归扩展上下文，线性注意力如何把 softmax 注意力改写成状态递推，以及 RWKV、RetNet、Griffin 等模型如何用常数状态换取效率，并讨论这种取舍的局限。"
categories: ["Advanced Topics"]
tags: ["Transformer-XL", "RWKV", "RetNet", "线性递归", "长上下文"]
series: ["高级专题"]
weight: 80
ShowToc: true
math: true
---

标准 Transformer 的注意力可以写成

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V.
\]

它有两个在长序列上很突出的特征：每增加一个 token，解码时都要把历史 K/V 保存在缓存中，显存和读取量随序列长度线性增长；而整段序列一起训练时，注意力矩阵的计算与存储开销随长度平方增长。为了在更长上下文和更高效率之间取得平衡，研究者尝试把**递归（recurrence）**重新引入 Transformer 或序列建模：让模型维护一个随 token 更新的隐藏状态，从而在推理时以近似常数或固定窗口的状态继续处理任意长的序列。

“Recurrent Transformer”并不是单一模型的名称，而是一类思路的集合。本文沿着三条路线展开：段级递归（Transformer-XL、Compressive Transformer）、线性化注意力与状态递推（Linear Transformer、RWKV、RetNet），以及局部注意力与线性递归混合的架构（Griffin 等）。它们并没有取代标准 Transformer，而是在不同场景下交换“精确检索能力”与“长序列效率”。

## 1. Transformer-XL：用段级记忆突破固定窗口

原始 Transformer 在训练时通常把长文本切成固定长度的片段（segment）分别训练，片段之间没有信息流动；如果推理时直接滑窗，模型也看不到窗口外的内容。Transformer-XL 的做法是：当前片段计算注意力时，不仅看当前片段的隐藏状态，还看**上一片段缓存的隐藏状态**，形成段级递归（segment-level recurrence）。

设第 \(\tau\) 个片段的输入隐状态为 \(H_\tau\)，上一层缓存为 \(\tilde{H}_{\tau-1}\)（来自前一片段同一层）。注意力在拼接的上下文上计算：

\[
\tilde{H}_\tau = [\operatorname{sg}(\tilde{H}_{\tau-1}) \circ H_\tau],
\]

其中 \(\operatorname{sg}\) 表示 stop-gradient，即缓存的历史状态不参与向更早片段的反向传播。这样，第 \(\tau\) 段的每个位置都能直接关注上一段的信息，而计算量仍主要与当前段长度有关，不会为整个历史重建完整注意力图。缓存使得模型的有效感受野可以跨越多个片段，但状态本身仍然是上一段的隐藏表示，不是无限增长的可微记忆。

为了在复用缓存时正确区分位置，Transformer-XL 还需要**相对位置编码**：注意力分数不应取决于 query 和 key 的绝对位置，而应取决于它们的相对距离。它把位置信息分解为相对距离项，并重新参数化 query 投影。这一思想后来与 RoPE 等方法一起，成为长上下文 Transformer 的重要基础。

Transformer-XL 解决的是“固定长度片段之间没有记忆”的问题，但注意力仍局限在当前段加缓存段内，显存里保存的 KV 仍随缓存段长度线性增长，单段内的注意力仍是平方复杂度。它不是无限上下文方案，而是让模型以较小代价获得更长的有效上下文。

## 2. Compressive Transformer：压缩旧记忆

Transformer-XL 的内存只保留最近一段历史，更早的信息会被丢弃。Compressive Transformer 进一步维护两组记忆：**近期记忆（recent memory）** 和 **压缩记忆（compressed memory）**。随着序列推进，最旧的近期记忆被写出，并通过压缩函数（例如一维卷积或池化）压缩后放入压缩记忆；注意力同时读取近期记忆与压缩记忆。

这种设计把“保存所有历史状态”变成“保存更紧凑的历史摘要”，在有限内存下延长有效记忆跨度。代价是压缩本身会损失细节，且压缩函数和超参数需要设计；如果任务依赖逐字复现很久之前的内容，压缩记忆未必能保留足够信息。它仍然属于以注意力为核心的记忆扩展方法，而不是线性递归模型。

## 3. 线性注意力：把 softmax 换成核特征映射

从注意力公式出发，softmax 把每个 query 对所有 key 的分数做全局归一化，导致无法把历史信息压缩成固定大小的状态。线性注意力（Linear Attention）的想法是去掉 softmax 的指数归一化，用一个特征映射 \(\phi(\cdot)\) 近似相似度核：

\[
o_t = \frac{\phi(q_t)^\top \sum_{j\le t}\phi(k_j)v_j^\top}
{\phi(q_t)^\top \sum_{j\le t}\phi(k_j)}.
\]

这里分子是 query 特征与历史 key-value 外积之和的乘积，分母是 query 特征与历史 key 特征之和的内积；因果掩码体现为 \(j\le t\)。由于求和可以分解，定义状态矩阵与向量

\[
S_t = S_{t-1} + \phi(k_t)v_t^\top,
\qquad
z_t = z_{t-1} + \phi(k_t),
\]

则

\[
o_t = \frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t}.
\]

若每个头的 key 维度为 \(d_k\)、value 维度为 \(d_v\)，则 \(S_t\in\mathbb{R}^{d_k\times d_v}\)，\(z_t\in\mathbb{R}^{d_k}\)。推理时每来一个 token，只需更新 \(S_t,z_t\) 并做一次矩阵向量乘法，状态大小与序列长度无关，每个 token 的计算量为 \(O(d_k d_v)\)。训练时也可以利用前缀和或分块并行计算，将原本的 \(O(n^2 d)\) 注意力降到与序列长度线性的形式。

线性注意力给出了“常数状态”的数学模板，但直接使用简单核函数通常会削弱注意力对精确内容的检索能力，模型可能更难在长上下文中找到某个具体事实。后续的 RWKV、RetNet、Griffin 等工作，都在这个递推框架上加入门控、衰减、局部注意力或更好的训练表示。

## 4. RWKV、RetNet 与 Griffin

**RWKV** 的目标是结合 RNN 的推理效率与 Transformer 的并行训练能力。它使用类似 RNN 的递推来混合历史信息（时间混合模块中的 WKV 状态），同时通过 token shift 等设计和通道混合模块组织特征。推理时只需维护当前状态，显存不随生成长度增长；训练时可以像 Transformer 一样在序列维度并行计算。RWKV 的不同版本在状态更新细节上有所变化，但核心取舍是一致的：用固定大小的状态替代不断增长的 KV Cache。

**RetNet** 提出“保留（retention）”机制，在注意力分数上加入指数衰减，使历史贡献随时间衰减，并给出并行、递归与分块递归三种等价表示。指数衰减让状态可以递推更新，也带来对近期信息的偏好；多尺度衰减（不同头使用不同衰减率）用于兼顾局部与较长程的信息。与线性注意力类似，RetNet 在推理时保持常数状态，并尝试通过分块并行保持训练吞吐。

**Griffin** 则显式结合了两类机制：一部分层使用门控线性递归（RG-LRU），另一部分层使用局部注意力，形成混合架构；同一系列的 Hawk 是纯递归模型。局部注意力负责捕捉较近的、需要精确内容交互的信息，线性递归负责以低成本传播更长程的状态。这种“局部注意力 + 全局递归”的组合在近期高效模型中出现得越来越多，因为纯递归在状态容量和精确检索上有先天限制，而纯注意力在长序列上成本高。

## 5. 一个最小线性注意力实现

下面的 PyTorch 代码用逐 token 递推演示因果线性注意力，便于理解状态更新与归一化；它没有做分块并行优化，只适用于说明原理：

```python
import torch
import torch.nn.functional as F

def linear_attention(q, k, v):
    # q, k: (B, H, T, Dk), v: (B, H, T, Dv)
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    q, k = F.elu(q) + 1.0, F.elu(k) + 1.0  # 正特征映射，保证分母为正
    S = q.new_zeros(B, H, Dk, Dv)          # 状态矩阵
    z = q.new_zeros(B, H, Dk)              # 归一化累加
    outputs = []
    for t in range(T):
        k_t, v_t = k[:, :, t], v[:, :, t]
        S = S + k_t.unsqueeze(-1) * v_t.unsqueeze(-2)
        z = z + k_t
        num = torch.einsum("bhk,bhkv->bhv", q[:, :, t], S)
        den = torch.einsum("bhk,bhk->bh", q[:, :, t], z).clamp(min=1e-6)
        outputs.append(num / den.unsqueeze(-1))
    return torch.stack(outputs, dim=2)
```

作为对比，标准注意力需要保存每个历史位置的 K/V，状态大小为 \(O(n d)\)；这段代码中的 \(S\) 大小为 \(O(d_k d_v)\)，与 \(n\) 无关。实际的高效实现不会逐 token 循环，而是使用分块（chunkwise）计算、融合 kernel 和并行扫描来提升 GPU 利用率。

## 6. 取舍与局限

| 方案 | 训练并行性 | 推理状态 | 精确检索/复制能力 | 主要代价 |
| --- | --- | --- | --- | --- |
| 标准注意力 | 高（序列维并行） | KV Cache 随长度线性增长 | 强 | 长序列计算与显存成本高 |
| Transformer-XL | 段内并行，段间递归 | 最近一段缓存 | 中，取决于缓存段 | 仍是局部/有限上下文 |
| 线性注意力 | 前缀和/分块并行 | 固定大小矩阵状态 | 较弱 | 核近似、状态容量有限 |
| RWKV / RetNet | 并行训练 + 递归推理 | 常数大小状态 | 中到较弱，取决于设计 | 新算子与生态 |
| Griffin 等混合模型 | 局部注意力并行 + 递归 | 常数递归状态 + 局部 KV | 局部精确、全局压缩 | 架构与实现复杂 |

递归模型的主要风险是把历史压进固定大小状态后，**无法无损记住所有细节**。标准注意力的 KV Cache 虽然昂贵，却允许每个历史 token 在每一步被精确检索；线性递归的状态则是持续写入、覆盖与衰减的摘要。对于需要从长文档中准确引用某个罕见事实、严格复制长文本或做复杂多跳检索的任务，状态压缩可能不够。局部注意力能缓解近期信息的精确性，但不能完全替代全局注意力的灵活性。

此外，这类模型的训练和推理依赖专门 kernel（如并行扫描、分块递推），其软件生态、数值稳定性和长度泛化仍需针对具体实现验证。Scaling Laws 是否与标准 Transformer 完全一致，也因架构与数据而异。更现实的态度是把它们看作一种**效率光谱**：在长序列、流式生成和资源受限场景中，递归与混合架构可能提供更好的吞吐/显存曲线；而在需要强精确检索或生态成熟度的场景，标准注意力加 FlashAttention、PagedAttention 仍是基线。

## 参考资料

1. Dai, Z. et al. *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context*. ACL 2019. arXiv:1901.02860. https://arxiv.org/abs/1901.02860
2. Rae, J. W. et al. *Compressive Transformers for Long-Range Sequence Modelling*. ICLR 2020. arXiv:1911.05507. https://arxiv.org/abs/1911.05507
3. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. ICML 2020. arXiv:2006.16236. https://arxiv.org/abs/2006.16236
4. Peng, B. et al. *RWKV: Reinventing RNNs for the Transformer Era*. Findings of EMNLP 2023. arXiv:2305.13048. https://arxiv.org/abs/2305.13048
5. Sun, Y. et al. *Retentive Network: A Successor to Transformer for Large Language Models*. 2023. arXiv:2307.08621. https://arxiv.org/abs/2307.08621
6. De, S. et al. *Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models*. 2024. arXiv:2402.19427. https://arxiv.org/abs/2402.19427
