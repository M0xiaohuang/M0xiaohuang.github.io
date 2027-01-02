---
title: "Feed Forward Network、GeLU 与 SwiGLU"
date: 2026-12-28T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从逐位置前馈网络的基本结构出发，对比 ReLU、GeLU 与 SwiGLU，解释门控机制和 8/3 d 中间维度的参数对齐，并给出 PyTorch 实现。"
summary: "说明 Transformer 中 FFN 的位置与作用，推导 GeLU 的近似公式和 SwiGLU 的门控形式，解释为什么 LLaMA 等模型把中间维度设为约 8/3 d 而不是 4d，并计算参数量与比较不同激活函数。"
categories: ["Transformer Architecture"]
tags: ["FFN", "SwiGLU", "GeLU", "激活函数", "LLaMA"]
series: ["Transformer 架构"]
weight: 50
ShowToc: true
math: true
---

在 Transformer Block 里，注意力负责让不同 token 交换信息，而 **Feed Forward Network（FFN）** 负责对每个 token 的表示做非线性变换。它不混合序列位置，却占据了大模型的大部分参数。随着模型演进，FFN 的激活函数从 ReLU 走向 GeLU，再到如今常见的 SwiGLU。本文讨论这些设计的动机、公式、参数量与实现；Block 的整体组织可先看 [Transformer 整体架构](/posts/transformer-overall-architecture/)，归一化与残差的位置见 [残差、LayerNorm 与 RMSNorm](/posts/transformer-residual-norm-block/)。

## 1. FFN 在 Transformer 中的位置

标准 FFN 是一个逐位置的两层前馈网络。对 token 表示 \(x\in\mathbb{R}^{d}\)，忽略偏置时写成

\[
\operatorname{FFN}(x)=\phi(xW_1)W_2,
\qquad
W_1\in\mathbb{R}^{d\times d_{\mathrm{ff}}},\ 
W_2\in\mathbb{R}^{d_{\mathrm{ff}}\times d},
\]

其中 \(\phi\) 是激活函数。第一层把维度从 \(d\) 升到中间维度 \(d_{\mathrm{ff}}\)，第二层再降回 \(d\)。对批量序列 \(X\in[B,S,d]\)，线性层只作用在最后一维：

\[
X\in[B,S,d]
\;\longrightarrow\;
\phi(XW_1)\in[B,S,d_{\mathrm{ff}}]
\;\longrightarrow\;
\phi(XW_1)W_2\in[B,S,d].
\]

同一个 \(W_1,W_2\) 被所有 batch 和所有位置共享。在 Pre-Norm Block 中，它通常写成

\[
x \leftarrow x+\operatorname{FFN}(\operatorname{Norm}(x)).
\]

原始 Transformer 使用 ReLU，取 \(d_{\mathrm{ff}}=4d\)，并在两层都加偏置；现代 decoder-only 模型则常使用 GeLU 或 SwiGLU，且多数线性层去掉偏置。由于注意力的输出是不同位置 Value 的加权和，FFN 随后对每个位置独立施加同一个非线性映射，可以理解为在特征维度上做“记忆与变换”。原始论文中 \(d=512\)、\(d_{\mathrm{ff}}=2048\)，FFN 已是每个 Block 中参数量最大的子层。

## 2. GeLU：平滑的门控

**ReLU** 定义为 \(\operatorname{ReLU}(x)=\max(0,x)\)，计算简单，但负半轴梯度恒为 0，可能出现“死亡神经元”，且在 0 点不可导。**GeLU**（Gaussian Error Linear Units）由 Hendrycks 和 Gimpel 在 2016 年提出，定义为

\[
\operatorname{GeLU}(x)=x\,\Phi(x)
=x\cdot\frac{1}{2}\left(1+\operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)\right),
\]

其中 \(\Phi(x)\) 是标准正态分布的累积分布函数。直观上，它把输入 \(x\) 乘以一个“\(x\) 有多大概率大于标准正态随机变量”的平滑门控：正数区域接近恒等映射，负数区域被平滑压向 0，但并非直接截断。因此它比 ReLU 更平滑，负值附近仍保留微小梯度。

工程中常用 tanh 近似：

\[
\operatorname{GeLU}(x)
\approx
\frac{x}{2}\left(1+\tanh\left(\sqrt{\frac{2}{\pi}}
\left(x+0.044715x^3\right)\right)\right).
\]

它与精确形式误差很小，避免了某些硬件上较慢的 `erf` 实现。GeLU 被 BERT、GPT-2 和 GPT-3 等模型采用；在这些模型里 FFN 仍是两个矩阵，\(d_{\mathrm{ff}}\) 常取 \(4d\)，每个 token 的 FFN 参数量约为 \(2\times d\times 4d=8d^2\)，不含偏置。

## 3. SwiGLU：带门控的 FFN

SwiGLU 来自 Shazeer 2020 年对 GLU（Gated Linear Unit）变体的系统比较。GLU 的核心思想是让两条线性分支相乘：一条经过激活函数充当“门”，另一条提供被门控的内容。SwiGLU 把门控激活换成 Swish，并作用于前馈网络：

\[
\operatorname{SwiGLU}(x)
=\left(\operatorname{Swish}_\beta(xW_g)\odot (xW_u)\right)W_d.
\]

其中 \(\odot\) 是逐元素乘法，

\[
\operatorname{Swish}_\beta(z)=z\,\sigma(\beta z),
\]

\(\sigma\) 是 sigmoid；最常见的取法 \(\beta=1\)，此时也称为 SiLU。矩阵形状为

\[
W_g,W_u\in\mathbb{R}^{d\times d_{\mathrm{ff}}},
\qquad
W_d\in\mathbb{R}^{d_{\mathrm{ff}}\times d}.
\]

因此一次 SwiGLU 前向包含两个升维投影 \(W_g,W_u\)，逐元素门控后再经过降维矩阵 \(W_d\)（常称为 `down_proj`）。在批量输入下：

\[
[B,S,d]
\xrightarrow{W_g,W_u}
[B,S,d_{\mathrm{ff}}]\times[B,S,d_{\mathrm{ff}}]
\xrightarrow{\text{逐元素乘法}}
[B,S,d_{\mathrm{ff}}]
\xrightarrow{W_d}
[B,S,d].
\]

与 GeLU 的“单路激活”相比，SwiGLU 多了一条可学习的门控分支，能表达输入特征之间更复杂的乘法交互。Shazeer 的实验显示，在相近参数预算下，GLU 变体通常优于普通 ReLU/GeLU FFN，其中 SwiGLU 表现突出。这也是 LLaMA 系列采用 SwiGLU 的直接原因。

## 4. 为什么中间维度约为 \(8/3\,d\)

这是最容易被忽略的细节。标准 FFN 只有两个大矩阵：

\[
P_{\mathrm{standard}}
=2\,d\,d_{\mathrm{ff}}.
\]

当 \(d_{\mathrm{ff}}=4d\) 时，\(P_{\mathrm{standard}}=8d^2\)。

而 SwiGLU 有三个大矩阵 \(W_g,W_u,W_d\)：

\[
P_{\mathrm{SwiGLU}}
=3\,d\,d_{\mathrm{ff}}.
\]

如果仍取 \(d_{\mathrm{ff}}=4d\)，参数量会变成 \(12d^2\)，比同样宽度的标准 FFN 多出 50%，这会让“SwiGLU 更好”与“参数更多”混在一起。为了在相同参数预算下比较并保持模型规模可控，令两者相等：

\[
3\,d\,d_{\mathrm{ff}}=8d^2
\quad\Longrightarrow\quad
d_{\mathrm{ff}}=\frac{8}{3}d\approx 2.667d.
\]

这就是 \(8/3\,d\) 的来历：它不是神秘的最优比例，而是**参数量对齐**的结果。LLaMA 论文明确采用 SwiGLU，并把隐藏维度设为 \(8/3\,d\) 后向上取 256 的倍数。以 LLaMA 7B 为例，\(d=4096\)，理论值 \(8/3\times 4096\approx 10922.7\)，取整到 256 的倍数为 11008：

\[
P_{\mathrm{standard}}=2\times 4096\times 16384\approx 134.2\text{M},
\]

\[
P_{\mathrm{SwiGLU}}=3\times 4096\times 11008\approx 135.3\text{M}.
\]

两者只差约 0.8%。若 SwiGLU 仍用 \(d_{\mathrm{ff}}=16384\)，单层 FFN 将约有 201.3M 参数，是前者的 1.5 倍。注意 \(d_{\mathrm{ff}}\) 不必严格等于 \(8/3\,d\)：只要硬件对齐和参数预算允许，模型设计者可以选择其他比例；\(8/3\) 只是参数对齐下最常用的默认值。

## 5. PyTorch 实现

下面的 `SwiGLU` 模块直接对应上述公式，`F.silu` 即 \(\beta=1\) 的 Swish；省略偏置与 LLaMA 的常见配置一致。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        # x: [B, S, d_model]
        gate = F.silu(self.w_gate(x))    # Swish_1(x W_g), [B, S, d_ff]
        up = self.w_up(x)                # x W_u,             [B, S, d_ff]
        return self.w_down(gate * up)    # [B, S, d_model]

def swiglu_hidden(d_model, multiple=256):
    raw = 8 * d_model // 3
    return ((raw + multiple - 1) // multiple) * multiple

x = torch.randn(2, 16, 4096)             # [B=2, S=16, d=4096]
ffn = SwiGLU(d_model=4096, d_ff=swiglu_hidden(4096))
y = ffn(x)
print(y.shape)                           # torch.Size([2, 16, 4096])
print(swiglu_hidden(4096))               # 11008
```

`swiglu_hidden(4096)` 先把 \(8d/3\) 向下取整，再向上对齐到 256 的倍数，得到 11008。中间张量 `gate` 和 `up` 都是 \([2,16,11008]\)，逐元素相乘不改变形状，最后由 `w_down` 降回 \([2,16,4096]\)。真实实现中，为了减少访存，常把前两个投影合并成一个输出 \(2d_{\mathrm{ff}}\) 维的线性层，再切分或按块计算；数学上完全等价。

## 6. 真实模型与方案对比

LLaMA 是 SwiGLU 在开源大模型中普及的关键推手：LLaMA 7B 使用 \(d=4096\)、\(d_{\mathrm{ff}}=11008\) 的 SwiGLU，LLaMA 2 延续了这一设计；PaLM 等模型也采用 SwiGLU 风格的门控前馈网络。相对地，GPT-2/GPT-3 使用 GeLU FFN，原始 Transformer 使用 ReLU FFN。这些选择与各自时代的训练框架、硬件内核和实验结果有关，并不是简单的“新激活函数必然全面胜出”。

| 方案 | 大矩阵数量 | \(d_{\mathrm{ff}}=4d\) 时参数量 | 优点 | 代价 |
| --- | --- | --- | --- | --- |
| ReLU | 2 | \(8d^2\) | 计算便宜、稀疏激活 | 硬截断，可能死亡神经元 |
| GeLU | 2 | \(8d^2\) | 平滑、经验上稳定，BERT/GPT 常用 | 需要 `erf` 或 tanh 近似 |
| SwiGLU | 3 | \(12d^2\) | 门控增强表达，参数对齐下效果常更好 | 多一个矩阵与逐元素门控，内核更复杂 |

公平比较 SwiGLU 与 GeLU 时，应把中间维度调整为约 \(8/3\,d\)，使两者参数量接近；否则多出来的 50% 参数本身就会带来提升。即使参数对齐，门控带来的三个矩阵和额外激活也会影响具体硬件上的吞吐，因此实际选择还要结合训练与推理效率。总体而言，FFN 的设计体现了 Transformer 的一个特点：结构看似简单，但中间维度的比例、激活函数和门控方式都会显著影响参数分配与模型质量。更多架构话题可回到 [Transformer 架构专题](/topics/transformer-architecture/)。

## 参考资料

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. *Attention Is All You Need*. 2017. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
2. Dan Hendrycks, Kevin Gimpel. *Gaussian Error Linear Units (GELUs)*. 2016. [https://arxiv.org/abs/1606.08415](https://arxiv.org/abs/1606.08415)
3. Noam Shazeer. *GLU Variants Improve Transformer*. 2020. [https://arxiv.org/abs/2002.05202](https://arxiv.org/abs/2002.05202)
4. Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, et al. *LLaMA: Open and Efficient Foundation Language Models*. 2023. [https://arxiv.org/abs/2302.13971](https://arxiv.org/abs/2302.13971)
5. Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023. [https://arxiv.org/abs/2307.09288](https://arxiv.org/abs/2307.09288)
