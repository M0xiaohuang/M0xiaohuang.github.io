---
title: "Self-Attention：Q、K、V、缩放点积与因果掩码"
date: 2026-12-28T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "系统讲解 Self-Attention 的 Query/Key/Value、缩放点积公式、因果掩码、多头注意力与复杂度，并给出完整 PyTorch 实现和数值例子。"
summary: "从 Query、Key、Value 的直觉出发推导缩放点积注意力，解释除以根号 d_k 的方差原因，分析因果掩码和多头拆分的形状变化，并配以 PyTorch 实现和真实模型配置。"
categories: ["Transformer Architecture"]
tags: ["Self-Attention", "Multi-Head Attention", "因果掩码", "缩放点积注意力", "Transformer"]
series: ["Transformer 架构"]
weight: 30
ShowToc: true
math: true
---

Self-Attention 是 Transformer 的核心：序列中的每个位置都向其他位置“提问”，根据匹配程度聚合信息。它既能并行处理整段序列，又能建模任意距离的依赖。本文沿着“定义、缩放、掩码、多头、复杂度、代码”的顺序展开；整体位置可参考 [Transformer 整体架构](/posts/transformer-overall-architecture/)，Query/Key/Value 的注意力思想则可追溯到 Bahdanau 等人用于机器翻译的加性注意力。

## 1. Query、Key 与 Value

给定一段长度为 \(n\) 的输入 \(X\in\mathbb{R}^{n\times d}\)，其中每一行是一个 token 的 \(d\) 维表示。Self-Attention 用三个可学习矩阵把输入投影到三个角色：

\[
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V,
\]

其中 \(W_Q,W_K\in\mathbb{R}^{d\times d_k}\)，\(W_V\in\mathbb{R}^{d\times d_v}\)。得到 \(Q\in\mathbb{R}^{n\times d_k}\)、\(K\in\mathbb{R}^{n\times d_k}\)、\(V\in\mathbb{R}^{n\times d_v}\)。

可以把 Query 理解为“当前位置想找什么信息”，Key 理解为“每个位置用来被匹配的标签”，Value 理解为“匹配成功后实际取走的内容”。例如在句子“猫追老鼠，因为它很饿”中，位置“它”的 Query 需要寻找先行词；表示“猫”的 Key 与这个 Query 更匹配，于是“猫”的 Value 被较大权重地汇聚到“它”的表示中。因为 \(Q,K,V\) 都来自同一个 \(X\)，所以叫 **Self-Attention**。

## 2. 缩放点积注意力

最常用的打分方式是 Query 与 Key 的点积。完整公式为

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
\]

形状追踪如下：\(QK^\top\in\mathbb{R}^{n\times n}\)，元素 \((i,j)\) 是第 \(i\) 个 Query 与第 \(j\) 个 Key 的相似度；除以 \(\sqrt{d_k}\) 后按行做 softmax，得到一个每行和为 1 的权重矩阵 \(A\in\mathbb{R}^{n\times n}\)；最后 \(AV\in\mathbb{R}^{n\times d_v}\)。当 \(d_v=d_k\) 时，输出与输入在特征宽度上对齐，可以继续堆叠。这里的 softmax 是逐行进行的：第 \(i\) 行的权重只决定位置 \(i\) 如何汇总所有 Value，不要求列归一化。

### 2.1 为什么要除以 \(\sqrt{d_k}\)

设某个 Query 与某个 Key 的各个维度独立同分布，均值为 0、方差为 1。它们的点积为

\[
s=\sum_{r=1}^{d_k} q_r k_r.
\]

由于均值为 0，且各维度相互独立，\(\mathbb{E}[s]=\sum_r\mathbb{E}[q_r]\mathbb{E}[k_r]=0\)，而方差满足

\[
\operatorname{Var}(s)=\sum_{r=1}^{d_k}\operatorname{Var}(q_r k_r)
=d_k.
\]

所以点积的标准差是 \(\sqrt{d_k}\)。当 \(d_k=128\) 时，打分很容易落在几十的量级；这样的值送入 softmax 后，指数差距被放大，分布接近 one-hot。此时 softmax 的梯度会非常小，训练容易饱和、难以根据梯度调整注意力。除以 \(\sqrt{d_k}\) 后，

\[
\operatorname{Var}\left(\frac{s}{\sqrt{d_k}}\right)
=\frac{d_k}{d_k}=1,
\]

打分的尺度不随头维度增大而膨胀，softmax 能工作在梯度较健康的区间。更一般地，若元素方差为 \(\sigma^2\)，点积方差为 \(d_k\sigma^4\)，缩放后为 \(\sigma^2\)；核心是让分数尺度与 \(d_k\) 解耦。注意缩放发生在 softmax 之前，而不是对最终输出做事后归一化。

## 3. 因果掩码：不让未来泄题

Decoder-only 模型需要在位置 \(i\) 只根据 \(x_{\le i}\) 预测下一个 token。若允许它看见 \(x_{i+1},x_{i+2},\dots\)，训练损失会作弊，推理时也无法复现。**因果掩码**（causal mask）把未来位置的打分设为 \(-\infty\)：

\[
S_{ij}=
\begin{cases}
\dfrac{q_i^\top k_j}{\sqrt{d_k}}, & j\le i,\\[6pt]
-\infty, & j>i.
\end{cases}
\]

由于 \(\exp(-\infty)=0\)，softmax 之后第 \(i\) 行中所有 \(j>i\) 的权重恰好为 0，权重只会分配给前缀 \(1,\dots,i\)。用矩阵表示，就是对上三角部分（不含主对角线）做掩码：

\[
M_{ij}=1\ \text{若}\ j>i,\qquad
S\leftarrow S\ \text{with}\ S_{ij}=-\infty\ \text{当}\ M_{ij}=1.
\]

这样，训练时整段序列可以一次前向并行计算，但每个位置的信息流仍然只向过去看。需要区分的是，**因果掩码**作用在 Query-Key 位置上以阻止未来信息；**padding mask** 则用于屏蔽批次中补齐的无效 token，通常作用在 Key 的列上。二者可以同时使用。

## 4. 多头注意力

一个注意力头只能用一个相似度子空间聚合信息。多头注意力让模型在不同子空间里并行关注不同关系：语法依赖、指代、局部搭配等。设模型宽度为 \(d_{\text{model}}\)，头数为 \(h\)，通常取 \(d_h=d_{\text{model}}/h\)。第 \(i\) 个头的投影和输出为

\[
Q_i=XW_Q^{(i)},\quad K_i=XW_K^{(i)},\quad V_i=XW_V^{(i)},
\]

\[
\operatorname{head}_i
=\operatorname{Attention}(Q_i,K_i,V_i)\in\mathbb{R}^{n\times d_h}.
\]

把 \(h\) 个头沿特征维拼接，再乘输出投影矩阵 \(W_O\in\mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}\)：

\[
\operatorname{MultiHead}(X)
=\operatorname{Concat}(\operatorname{head}_1,\dots,\operatorname{head}_h)W_O.
\]

拼接结果为 \([n,h d_h]=[n,d_{\text{model}}]\)，乘 \(W_O\) 后仍是 \([n,d_{\text{model}}]\)。其中 \(W_O\) 把各头的信息重新混合，使输出维度与残差主干对齐。若把每个头的 \(W_Q^{(i)}\) 按列拼起来，就得到形状 \([d_{\text{model}},d_{\text{model}}]\) 的大矩阵；因此在不计偏置时，\(W_Q,W_K,W_V,W_O\) 四个投影的总参数量约为 \(4d_{\text{model}}^2\)，并不随头数线性增加，但头数和每头维度会改变注意力的计算方式与表达能力。对批量输入，形状只需在最前面加一维：\(X\in[B,n,d]\)，每个头为 \([B,n,d_h]\)，输出仍为 \([B,n,d_{\text{model}}]\)。

## 5. 计算复杂度

对一个长度为 \(n\)、宽度为 \(d\)、头数为 \(h\) 的序列，每个头的 \(QK^\top\) 需要计算 \(n\times n\) 个内积，每个内积长度 \(d_h\)，因此打分为 \(O(n^2d_h)\)；对 \(h\) 个头求和，因 \(h d_h=d\)，得到 \(O(n^2d)\)。按权重聚合 \(V\) 同样需要 \(O(n^2d)\)，softmax 另需 \(O(n^2)\)。如果没有融合内核而显式保存注意力矩阵，每个头需要 \([B,n,n]\) 的存储，整体为 \(O(Bhn^2)\)，这使长上下文场景的显存开销迅速上升。

除此之外，输入输出投影约为 \(O(nd^2)\)，FFN 也约占 \(O(nd^2)\)。短序列时投影可能占主导，序列变长后 \(O(n^2d)\) 的注意力成为瓶颈。FlashAttention 通过分块计算和重计算，在不显式物化完整 \(n\times n\) 矩阵的情况下得到精确的 softmax 注意力，从而降低显存访问开销；它并没有改变注意力的渐近复杂度。想进一步降低 KV 侧的显存与带宽，可以阅读 [MQA 与 GQA](/posts/transformer-mqa-gqa/)。

## 6. 一个可以手算的数值例子

取 \(d_k=2\)，两个位置，且

\[
Q=K=V=\begin{pmatrix}1&0\\0&1\end{pmatrix},\qquad
\frac{QK^\top}{\sqrt{2}}
=\begin{pmatrix}0.707&0\\0&0.707\end{pmatrix}.
\]

先看无掩码情况。第一行打分为 \([0.707,0]\)，\(\exp(0.707)\approx 2.028\)，归一化后权重约为 \([0.670,0.330]\)，因此位置 1 会混入位置 2 的 Value。这显然不适合自回归生成。

加上因果掩码后，第一行变成 \([0.707,-\infty]\)，softmax 权重为 \([1,0]\)，输出第一行为 \([1,0]\)。第二行只屏蔽了不存在的未来位置，打分仍为 \([0,0.707]\)，权重约为 \([0.330,0.670]\)，输出第二行为 \([0.330,0.670]\)。最终

\[
\operatorname{Attention}(Q,K,V)
\approx
\begin{pmatrix}
1&0\\
0.330&0.670
\end{pmatrix}.
\]

因为这里 \(V=I\)，输出矩阵恰好等于注意力权重矩阵。可以看到：第一行不再受第二个 token 影响，而第二行按相关度聚合了两个位置。

## 7. PyTorch 实现

下面的实现包含缩放、因果掩码、多头拆分、拼接和输出投影，并与前文公式一一对应：

```python
import math
import torch
import torch.nn as nn

def scaled_dot_product_attention(q, k, v, causal=False):
    # q, k, v: [B, H, S, d_head]
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # [B,H,S,S]

    if causal:
        S = q.size(-2)
        mask = torch.triu(
            torch.ones(S, S, dtype=torch.bool, device=q.device),
            diagonal=1,
        )  # True 表示未来位置
        scores = scores.masked_fill(mask, float("-inf"))

    weights = scores.softmax(dim=-1)                  # [B,H,S,S]
    return weights @ v, weights                       # [B,H,S,d_head], [B,H,S,S]

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, causal=False):
        B, S, D = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_heads, self.d_head).transpose(1, 2)

        y, weights = scaled_dot_product_attention(q, k, v, causal=causal)
        y = y.transpose(1, 2).contiguous().view(B, S, D)
        return self.o_proj(y), weights
```

初始化时 `q_proj`、`k_proj`、`v_proj` 把 \(d_{\text{model}}\) 投影到 \(h d_h=d_{\text{model}}\)，`view` 与 `transpose` 把最后一维拆成 \([h,d_h]\) 再移到头维度。这里把三个投影写成独立线性层，方便和公式对应；工程实现常把它们合并成一个 `qkv_proj` 以提升吞吐，但数学上等价。`o_proj` 就是 \(W_O\)。

## 8. 真实模型中的头配置

头数和每头维度是架构设计的一部分，公开配置可以帮助我们建立数量级直觉：

- GPT-2 最小的 124M 模型使用 12 层、\(d_{\text{model}}=768\)、12 个注意力头，每头维度 \(768/12=64\)。
- Llama 2 7B 使用 32 层、\(d_{\text{model}}=4096\)、32 个查询头，每头维度 128；该规格使用标准多头注意力，而 Llama 2 70B 则改用分组查询注意力来压缩 KV Cache。
- GPT-3 175B 使用 96 层、\(d_{\text{model}}=12288\)、96 个头，每头维度 128。

在宽度固定时，增加头数会减小 \(d_h\)，使每个头的打分更“轻量”，但也压缩了单头的表示空间；减少头数则相反。因此头数并非独立的“越多越好”旋钮，而是与宽度、深度、KV 头和训练目标共同权衡的超参数。对于自回归模型，因果掩码与多头结构共同构成了 Decoder-only 主干的核心计算，后续输出如何变成词表概率，可继续阅读 [Logits 与 LM Head](/posts/transformer-logits-lm-head/)；如需理解位置如何进入注意力分数，则见 [位置编码与 RoPE](/posts/transformer-positional-encoding-rope/)。

## 参考资料

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. *Attention Is All You Need*. 2017. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
2. Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate*. 2015. [https://arxiv.org/abs/1409.0473](https://arxiv.org/abs/1409.0473)
3. Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. 2019. [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
4. Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, et al. *Language Models are Few-Shot Learners*. 2020. [https://arxiv.org/abs/2005.14165](https://arxiv.org/abs/2005.14165)
5. Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023. [https://arxiv.org/abs/2307.09288](https://arxiv.org/abs/2307.09288)
6. Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. 2022. [https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
