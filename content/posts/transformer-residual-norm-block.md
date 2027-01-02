---
title: "残差连接、LayerNorm、RMSNorm 与 Transformer Block"
date: 2026-12-29T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从梯度流解释残差连接，对比 LayerNorm 与 RMSNorm、Pre-Norm 与 Post-Norm，并给出完整 Pre-Norm Transformer Block 的 PyTorch 实现。"
summary: "说明残差连接如何提供梯度捷径，推导 LayerNorm 与 RMSNorm 的公式并比较二者差异，分析 Pre-Norm/Post-Norm 的训练稳定性，随后组合出完整的 Pre-Norm Block、final norm 以及 GPT-2、LLaMA 等真实模型配置。"
categories: ["Transformer Architecture"]
tags: ["LayerNorm", "RMSNorm", "残差连接", "Pre-Norm", "Transformer Block"]
series: ["Transformer 架构"]
weight: 60
ShowToc: true
math: true
---

单个注意力层或 FFN 并不难理解，真正让几十上百层网络能够稳定训练的是 Block 的组织方式：**残差连接**提供信息与梯度的捷径，**归一化**控制数值尺度，二者的相对位置又决定了训练稳定性。本文先讨论残差与 LayerNorm，再介绍更轻量的 RMSNorm，比较 Pre-Norm 与 Post-Norm，最后拼出一个完整的 Pre-Norm Transformer Block。注意力与 FFN 的细节分别见 [Self-Attention](/posts/transformer-self-attention/) 和 [FFN 与 SwiGLU](/posts/transformer-feed-forward-swiglu/)。

## 1. 残差连接与梯度流

设某个子层实现的映射为 \(F\)，残差连接把它改成

\[
y=x+F(x).
\]

这里要求 \(x,F(x),y\) 的形状一致，在 Transformer 中通常是 \([B,S,d]\)。对 \(x\) 求导：

\[
\frac{\partial y}{\partial x}
=I+\frac{\partial F}{\partial x}.
\]

因此反向传播时，上游梯度 \(\frac{\partial L}{\partial y}\) 传到 \(x\) 的路径包含两部分：

\[
\frac{\partial L}{\partial x} =
\frac{\partial L}{\partial y}
\left(I+\frac{\partial F}{\partial x}\right).
\]

即使子层雅可比 \(\frac{\partial F}{\partial x}\) 很小，梯度仍能沿单位矩阵 \(I\) 直接回传，这就是残差缓解梯度消失的核心机制。把多层展开，梯度是许多“恒等路径 + 子层路径”的乘积之和，恒等项保证至少有一条畅通的捷径。它并不自动解决梯度爆炸，仍需要合适的初始化与归一化。

从表示学习的角度看，可以把 \(x\) 看作一条贯穿所有层的**残差流（residual stream）**：每一层先读取当前状态，计算出更新量 \(F(x)\)，再把它加回流中。层与层之间通过加法累积信息，而不是完全替换表示，这让深层堆叠更容易优化，也让不同层可以逐步细化特征。

## 2. LayerNorm：对特征维做标准化

对一个 token 的 \(d\) 维表示 \(x\in\mathbb{R}^{d}\)，LayerNorm 先计算该向量在特征维度上的均值与方差：

\[
\mu=\frac{1}{d}\sum_{i=1}^{d}x_i,\qquad
\sigma^2=\frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2,
\]

再标准化并做可学习的仿射变换：

\[
\operatorname{LN}(x) =
\gamma\odot
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} +
\beta,
\]

其中 \(\gamma,\beta\in\mathbb{R}^{d}\) 是可学习参数，\(\epsilon\) 是防止除零的小常数。标准化后的每个 token 在特征维上均值为 0、方差约为 1；\(\gamma\) 与 \(\beta\) 让网络可以重新学习每个维度的缩放和偏移，避免表达能力被归一化限制。

关键点是 LayerNorm **对每个 token 独立计算**：输入为 \([B,S,d]\) 时，它只沿最后一维求统计量，输出仍为 \([B,S,d]\)。它不同于 BatchNorm，不依赖批内其他样本，因此在小批量、变长序列和自回归推理中都更自然，也不需要维护运行时统计量。原始 Transformer 与 BERT 都在子层输出后使用 LayerNorm。

## 3. RMSNorm：只保留均方根缩放

RMSNorm 由 Zhang 和 Sennrich 在 2019 年提出。它去掉了 LayerNorm 的均值中心化和偏置 \(\beta\)，只保留缩放：

\[
\operatorname{RMS}(x) =
\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon},
\]

\[
\operatorname{RMSNorm}(x) =
\gamma\odot\frac{x}{\operatorname{RMS}(x)}.
\]

这里仍保留可学习的逐维缩放 \(\gamma\in\mathbb{R}^{d}\)，但不再减去均值，也没有 \(\beta\)。从计算图看，RMSNorm 少了一次求均值、一次减法以及一组偏置参数，只需计算平方均值、开方和逐元素除法（实现中通常用 `rsqrt` 合并）。

为什么可以省去均值中心化？LayerNorm 的归一化不变量来自对“尺度”的重参数化，而减去均值主要影响方向上的平移；Zhang 和 Sennrich 通过实验观察到，在语言模型中 LayerNorm 的收益主要来自对输入尺度的重新缩放，重新中心化的作用相对有限，因此 RMSNorm 在更少计算和参数下仍能取得有竞争力的效果。需要说明，这是一种经验与假设结合的简化，并非在所有任务和模型上都必然优于 LayerNorm；但在大模型预训练中，它因简单、稳定且硬件友好而被广泛采用。

## 4. Pre-Norm 与 Post-Norm

归一化放在残差相加之前还是之后，形成了两种 Block：

**Post-Norm**（原始 Transformer）先做子层计算和残差相加，再做归一化：

\[
x_{l+1} =
\operatorname{Norm}\left(x_l+F_l(x_l)\right).
\]

**Pre-Norm**（GPT-2 之后广泛使用）先把输入归一化，再送入子层，最后加残差：

\[
x_{l+1} =
x_l+F_l\left(\operatorname{Norm}(x_l)\right).
\]

两者只差一个位置，但梯度性质不同。在 Pre-Norm 中，残差加法之前没有归一化，恒等路径 \(x_l\) 可以更直接地把梯度和表示传到后面的层；在 Post-Norm 中，每次加法之后都紧跟一次归一化，反向传播必须反复穿过归一化层。Xiong 等人在 2020 年的分析指出，Post-LN 在初始化时靠近输出的位置会产生较大的梯度，训练往往依赖学习率 warm-up 来维持稳定；Pre-LN 在初始化时的梯度行为更温和，更容易使用较大的学习率，也降低了对 warm-up 的依赖。需要补充的是，Post-LN 在精细调参和合适 warm-up 下仍能有很好的最终效果，并非被证明“错误”；只是在超大规模、深层堆叠的工程实践中，Pre-LN 的稳定性更受欢迎。

这种差异也解释了两个实践细节。第一，Pre-LN 模型通常在最后一个 Block 之后再加一个 **final norm**，因为主干残差流一路累加，输出前需要统一尺度；Post-LN 的最后一个子层已经以归一化结束，通常不再需要额外的 final norm。第二，Pre-LN 中送入注意力和 FFN 的是归一化后的副本，残差流本身不被归一化，因此各子层读取到的是尺度稳定但保留原始信息的表示。

## 5. 完整的 Pre-Norm Block 与 final norm

把两个子层放进一个 Pre-Norm Block，前向过程如下（省略 dropout）：

\[
a=\operatorname{Norm}_1(x),
\]

\[
h=x+\operatorname{Attn}(a),
\]

\[
b=\operatorname{Norm}_2(h),
\]

\[
y=h+\operatorname{FFN}(b).
\]

所有张量的形状都是 \([B,S,d]\)。注意力输出经输出投影回到 \(d\) 维，FFN 也降维回 \(d\)，才能与残差主干相加。堆叠 \(N\) 个 Block 后，Pre-LN 模型一般再执行

\[
z=\operatorname{Norm}_{\mathrm{final}}(h_N),
\]

然后把 \(z\in[B,S,d]\) 送入 LM head，得到 \([B,S,V]\) 的 logits。下面的 PyTorch 代码实现了 RMSNorm、一个自洽的 Pre-Norm Block 和 final norm；这里 FFN 使用普通 SiLU 前馈网络作为示意，以便代码独立运行。

```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        # x: [..., d_model]
        rms = torch.rsqrt(
            x.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return x * rms * self.weight

class PreNormBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.norm1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.SiLU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(self, x):
        S = x.size(1)
        causal = torch.triu(
            torch.ones(S, S, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        h = self.norm1(x)
        attn_out, _ = self.attn(
            h, h, h, attn_mask=causal, need_weights=False
        )
        x = x + attn_out                 # [B, S, d]
        x = x + self.ffn(self.norm2(x))  # [B, S, d]
        return x

x = torch.randn(2, 16, 512)
block = PreNormBlock(d_model=512, n_heads=8)
y = block(x)                             # [2, 16, 512]
z = RMSNorm(512)(y)                      # final norm
print(y.shape, z.shape)                  # torch.Size([2,16,512]) ...
```

这段代码中 `RMSNorm` 的 `weight` 是可学习的 \(\gamma\)，`eps` 加在均方里再开方；`PreNormBlock` 的两个 `norm` 分别位于注意力和 FFN 之前，残差加法保持形状不变。`final norm` 是进入输出层前的独立归一化，不属于最后一个 Block 的子层，但在参数上同样是可学习的逐维缩放。

## 6. 真实模型如何组合这些部件

- **原始 Transformer（2017）**：采用 Post-Norm + LayerNorm + ReLU FFN；每个子层输出与输入相加后再归一化。
- **BERT**：采用 Post-Norm LayerNorm，并在 FFN 中使用 GeLU；它以 Encoder 堆叠为主，归一化位于残差相加之后。
- **GPT-2**：改用 Pre-Norm LayerNorm，把归一化移到每个子块的输入端，并在最后一个 Block 之后额外加入 final LayerNorm；FFN 使用 GeLU，位置编码为可学习嵌入。
- **LLaMA / Llama 2**：采用 Pre-Norm RMSNorm，注意力与 FFN 之前各一次 RMSNorm，主干末尾再有一次 final RMSNorm；FFN 为 SwiGLU，注意力使用 RoPE，线性层普遍去掉偏置。这些改动共同降低了归一化开销并简化了 Block。

可以看到，现代 LLM 的 Block 并没有推翻原始设计，而是在同一骨架上做“替换部件”：把 Post-Norm 换成 Pre-Norm 以稳定深层训练，把 LayerNorm 换成 RMSNorm 以减少计算，把 ReLU/GeLU FFN 换成 SwiGLU 以增强门控表达，再把绝对位置编码换成 RoPE。最终数据流仍然是“归一化 → 子层 → 残差相加”，最后经过 final norm 进入输出层。关于最终如何得到词表概率，请继续阅读 [Logits 与 LM Head](/posts/transformer-logits-lm-head/)；关于训练目标与优化，可参考 [LLM 训练专题](/topics/llm-training/)。

## 参考资料

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. *Attention Is All You Need*. 2017. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
2. Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton. *Layer Normalization*. 2016. [https://arxiv.org/abs/1607.06450](https://arxiv.org/abs/1607.06450)
3. Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, Tie-Yan Liu. *On Layer Normalization in the Transformer Architecture*. 2020. [https://arxiv.org/abs/2002.04745](https://arxiv.org/abs/2002.04745)
4. Biao Zhang, Rico Sennrich. *Root Mean Square Layer Normalization*. 2019. [https://arxiv.org/abs/1910.07467](https://arxiv.org/abs/1910.07467)
5. Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. 2019. [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
6. Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, et al. *LLaMA: Open and Efficient Foundation Language Models*. 2023. [https://arxiv.org/abs/2302.13971](https://arxiv.org/abs/2302.13971)
