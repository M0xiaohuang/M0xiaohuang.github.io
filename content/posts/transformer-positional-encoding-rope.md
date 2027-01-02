---
title: "位置编码与 RoPE：让 Transformer 感知顺序"
date: 2026-12-27T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从自注意力的置换等变性出发，推导正弦位置编码与 RoPE 旋转位置编码，并说明 base 参数和上下文扩展的基本思路。"
summary: "解释 Transformer 为什么必须显式注入顺序信息，对比正弦位置编码、可学习位置编码与 RoPE，给出 RoPE 的复数与旋转矩阵推导、PyTorch 实现以及 Llama、Qwen 等模型中的应用。"
categories: ["Transformer Architecture"]
tags: ["RoPE", "位置编码", "位置嵌入", "Transformer", "长上下文"]
series: ["Transformer 架构"]
weight: 20
ShowToc: true
math: true
---

Self-Attention 本身是一个“集合运算”：它根据 token 之间的内容相似度分配权重，却不知道谁在前、谁在后。没有位置信息的 Transformer 就像一袋词，能看见“狗”“咬”“人”，却难以区分“狗咬人”和“人咬狗”。本文从这一性质出发，依次介绍正弦位置编码、可学习位置编码和目前 LLM 中最常见的 RoPE，并给出可以落地的 PyTorch 实现。阅读前可先回顾 [Self-Attention](/posts/transformer-self-attention/) 与 [Transformer 整体架构](/posts/transformer-overall-architecture/)。

## 1. 自注意力为什么需要位置

设输入序列为 \(X\in\mathbb{R}^{n\times d}\)，自注意力先计算

\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,
\]

再对每一行做加权求和。若用一个置换矩阵 \(P\) 打乱 token 的顺序，由于 \(P\) 不改变每个 token 自身的向量，也不改变任意两个 token 之间的内积，只是重新排列了“谁和谁配对”，因此有

\[
\operatorname{Attn}(PX)=P\operatorname{Attn}(X).
\]

这就是**置换等变性**：输出会跟着输入一起换位置，模型无法仅凭注意力区分原始顺序。叠加多少层自注意力都保持这一性质，所以必须在输入或注意力计算中显式注入位置。常见做法有三类：把位置向量加到嵌入上（正弦或可学习位置编码），以及在计算注意力时旋转 Query 和 Key（RoPE）。

## 2. 正弦位置编码

Vaswani 等人在原始 Transformer 中提出固定的正弦位置编码。对位置 \(pos\in\{0,1,\dots\}\)、维度索引 \(i\in\{0,1,\dots,d/2-1\}\)，定义

\[
PE_{(pos,2i)}=\sin\left(\frac{pos}{10000^{2i/d}}\right),
\qquad
PE_{(pos,2i+1)}=\cos\left(\frac{pos}{10000^{2i/d}}\right).
\]

每一对维度使用同一个频率 \(\omega_i=10000^{-2i/d}\)，因此可以写成

\[
PE_{pos}=\left[\sin(pos\,\omega_0),\cos(pos\,\omega_0),\dots,
\sin(pos\,\omega_{d/2-1}),\cos(pos\,\omega_{d/2-1})\right].
\]

这个设计有三个直觉。第一，不同维度对有不同的波长，粗略地从约 \(2\pi\) 到约 \(2\pi\times 10000\)，类似用二进制多位表示整数：低位变化快，高位变化慢，组合起来能编码较大的位置范围。第二，对固定偏移 \(k\)，\(PE_{pos+k}\) 与 \(PE_{pos}\) 的对应维度之间是二维旋转关系，使模型更容易学习相对位置。第三，它没有可学习参数，理论上可以计算任意长的位置；但“能算出来”不等于模型在训练长度之外仍能稳定利用这些频率。

使用时，先查表得到 \(PE\in\mathbb{R}^{S\times d}\)，再与形状为 \([B,S,d]\) 的 token 嵌入相加。它和位置编码本身都是逐元素操作，不改变张量形状。

## 3. 可学习位置编码

另一种做法是维护一个形状为 \([L_{\max},d]\) 的可学习矩阵，位置 \(pos\) 对应其中一行，再与 token 嵌入相加。BERT、GPT-2 都采用过这种方式。它的优点是实现简单、完全由数据决定各位置该有什么表示，不必手工选择频率；缺点是长度上限被写死为 \(L_{\max}\)，一旦超过训练时的最大位置就没有对应向量，而且模型没有显式的相对位置归纳偏置，通常不能直接外推到更长上下文。实践中可以通过位置插值把更长序列映射回训练范围，但这属于额外的扩展手段。

## 4. RoPE：旋转 Query 和 Key

RoPE（Rotary Position Embedding）由 Su 等人在 RoFormer 中提出。它不修改 token 嵌入，而是在每个注意力头内，根据绝对位置旋转 Query 和 Key，使得旋转后的内积只依赖两个 token 的相对距离。

设每个头的维度为 \(d_h\)，且为偶数。取位置 \(m\)，定义一组频率

\[
\theta_i=\mathrm{base}^{-2i/d_h},\qquad i=0,1,\dots,d_h/2-1,
\]

其中 \(\mathrm{base}\) 常取 \(10000\)。把向量按相邻维度配对，即 \((x_{2i},x_{2i+1})\)，在第 \(i\) 对上的旋转矩阵为

\[
R(m,i)=
\begin{pmatrix}
\cos(m\theta_i) & -\sin(m\theta_i)\\
\sin(m\theta_i) & \cos(m\theta_i)
\end{pmatrix}.
\]

对 Query 和 Key 的每一对维度分别左乘该矩阵：

\[
\begin{pmatrix}q'_{2i}\\ q'_{2i+1}\end{pmatrix}
=R(m,i)
\begin{pmatrix}q_{2i}\\ q_{2i+1}\end{pmatrix},
\qquad
\begin{pmatrix}k'_{2i}\\ k'_{2i+1}\end{pmatrix}
=R(n,i)
\begin{pmatrix}k_{2i}\\ k_{2i+1}\end{pmatrix}.
\]

所有维度对共享位置 \(m\)，但使用不同的频率 \(\theta_i\)。这就是 RoPE 的**维度配对公式**：频率索引 \(i\) 对应维度 \((2i,2i+1)\)，角度为该位置的 \(m\theta_i\)。另一种工程实现采用“前半维与后半维配对”，即把第 \(j\) 维与第 \(j+d_h/2\) 维配对，并把角度表重复两遍；它和相邻配对只差一个固定的通道重排，数学上等价。

### 4.1 为什么内积只依赖相对位置

由于旋转矩阵满足 \(R(m)^\top R(n)=R(n-m)\)，对每一对维度都有

\[
(R(m)q)^\top (R(n)k)
=q^\top R(m)^\top R(n)k
=q^\top R(n-m)k.
\]

把所有维度对相加，就得到

\[
\langle \operatorname{RoPE}(q,m),\operatorname{RoPE}(k,n)\rangle
=\sum_{i=0}^{d_h/2-1}
\begin{pmatrix}q_{2i}\\q_{2i+1}\end{pmatrix}^{\top}
R(n-m,i)
\begin{pmatrix}k_{2i}\\k_{2i+1}\end{pmatrix}.
\]

右侧只出现 \(n-m\)，绝对位置 \(m,n\) 被消去了。因此位置 \(m\) 的 Query 与位置 \(n\) 的 Key 的注意力打分只取决于它们的相对位移，这正是我们希望注入的归纳偏置。

用复数表示会更紧凑。令

\[
z_{q,i}=q_{2i}+\mathrm{i}\,q_{2i+1},\qquad
z_{k,i}=k_{2i}+\mathrm{i}\,k_{2i+1},
\]

则旋转等价于乘以单位复数：

\[
z'_{q,i}=z_{q,i}e^{\mathrm{i}m\theta_i},\qquad
z'_{k,i}=z_{k,i}e^{\mathrm{i}n\theta_i}.
\]

对应内积为

\[
\operatorname{Re}\left(z'_{q,i}\overline{z'_{k,i}}\right)
=\operatorname{Re}\left(z_{q,i}\overline{z_{k,i}}\,
e^{\mathrm{i}(m-n)\theta_i}\right),
\]

同样只含相对位移 \(m-n\)。Value 不参与打分，因此通常不做旋转；RoPE 只作用于每个头的 Query 和 Key。

## 5. PyTorch 实现

下面按相邻维度配对实现 RoPE。`cos`、`sin` 只需计算一次并缓存，形状为 \([S,d_h/2]\)，在应用到多头张量时广播到 \([B,H,S,d_h/2]\)。

```python
import torch

def precompute_rope(seq_len, head_dim, base=10000.0, device=None):
    assert head_dim % 2 == 0
    i = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    theta = base ** (-i / head_dim)             # [d_h / 2]
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, theta)             # [S, d_h / 2]
    return freqs.cos(), freqs.sin()

def apply_rope(x, cos, sin):
    # x: [B, H, S, d_h]
    cos = cos.to(device=x.device, dtype=x.dtype)[None, None]  # [1,1,S,d_h/2]
    sin = sin.to(device=x.device, dtype=x.dtype)[None, None]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = torch.stack(
        (x_even * cos - x_odd * sin,
         x_even * sin + x_odd * cos),
        dim=-1,
    )                                            # [B,H,S,d_h/2,2]
    return out.flatten(-2)                       # [B,H,S,d_h]

# 示例：2 个样本、8 个头、序列长度 10、每头 64 维
q = torch.randn(2, 8, 10, 64)
k = torch.randn(2, 8, 10, 64)
cos, sin = precompute_rope(seq_len=10, head_dim=64, base=10000.0)
q_rot = apply_rope(q, cos, sin)
k_rot = apply_rope(k, cos, sin)
scores = q_rot @ k_rot.transpose(-2, -1)        # [2,8,10,10]
```

代码中的 `theta` 正是 \(\mathrm{base}^{-2i/d_h}\)：`torch.arange(0, head_dim, 2)` 生成 \(2i\)，除以 `head_dim` 后取幂。注意每一步都保持形状可追踪：Q、K 旋转后仍为 \([B,H,S,d_h]\)，注意力分数仍为 \([B,H,S,S]\)。实际训练中通常只在序列末尾追加新 token 时缓存历史 Key 的旋转结果，避免重复计算。

## 6. base、上下文长度与应用

RoPE 本身不引入额外参数，却引入了一个重要的超参数 \(\mathrm{base}\)。从 \(\theta_i=\mathrm{base}^{-2i/d_h}\) 可见，base 越大，各维度旋转越慢，最长波长越长，位置之间的区分范围也越大。LLaMA 使用 RoPE 与 10000 的 base；Llama 3 的公开配置将 base 提高到 500000，以支撑更长的训练上下文。Qwen 系列同样在注意力中采用 RoPE，并把 `rope_theta` 作为模型配置的一部分。

这自然引出上下文扩展问题：如果训练时只见过 4K 长度，推理时直接输入 32K，部分维度会转到训练分布之外的角度。常见思路包括位置插值（把超长位置压缩到训练范围内）、NTK-aware 频率缩放（调整 base 或按频率改变旋转速度），以及 YaRN 这类结合频率缩放与注意力温度修正的方法。它们通常无需从头训练，而是在少量长文本上继续微调。这里只作引子，不展开具体推导。

| 方法 | 注入方式 | 额外参数 | 相对位置 | 长度外推 |
| --- | --- | --- | --- | --- |
| 正弦编码 | 加到嵌入 | 无 | 旋转结构隐含 | 理论可用，实际有限 |
| 可学习编码 | 加到嵌入 | \([L_{\max},d]\) | 无显式约束 | 受限于最大位置 |
| RoPE | 旋转每头 Q/K | 无 | 分数只依赖相对位置 | 可通过调整 base 等方式扩展 |

## 参考资料

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. *Attention Is All You Need*. 2017. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
2. Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021. [https://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)
3. Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, et al. *LLaMA: Open and Efficient Foundation Language Models*. 2023. [https://arxiv.org/abs/2302.13971](https://arxiv.org/abs/2302.13971)
4. Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, et al. *The Llama 3 Herd of Models*. 2024. [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)
5. Qwen Team. *Qwen2 Technical Report*. 2024. [https://arxiv.org/abs/2407.10671](https://arxiv.org/abs/2407.10671)
6. Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *YaRN: Efficient Context Window Extension of Large Language Models*. 2023. [https://arxiv.org/abs/2309.00071](https://arxiv.org/abs/2309.00071)
