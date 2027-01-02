---
title: "Scaling Laws：从 Kaplan 到 Chinchilla"
date: 2026-12-31T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "用幂律描述参数量、数据量、计算量与语言建模损失的关系，推导 6ND 计算预算，对比 Kaplan 与 Chinchilla 的最优配比，并讨论数据上限与推理成本。"
summary: "Scaling Laws 把“把模型做大”从经验直觉变成可检验的定量规律。本文解释 Kaplan 等人的幂律拟合、约 6ND 的训练计算量估算，以及 Chinchilla 如何修正参数与数据的配比，并给出手算例子与局限。"
categories: ["LLM Training"]
tags: ["Scaling Laws", "Chinchilla", "计算预算", "幂律", "预训练"]
series: ["LLM 训练"]
weight: 60
ShowToc: true
math: true
---

在预训练阶段，研究者很早就观察到一个稳定现象：模型参数量、训练数据量或计算预算增加时，验证集损失会沿着一条平滑的幂律曲线下降。**Scaling Laws（缩放定律）** 试图用少量实验拟合这条曲线，从而回答一个非常实际的问题：给定固定的计算预算，应该训练多大的模型、喂多少 token？

这不是“模型越大越好”的口号，而是一组关于**如何分配预算**的经验规律。理解它需要先分清三个变量：参数量 \(N\)、训练 token 数 \(D\)、训练计算量 \(C\)。它们不是独立的，给定 \(N\) 和 \(D\) 后，训练所需的 FLOPs 近似由 \(C\approx 6ND\) 决定。不同的 Scaling Law 工作，主要差别就在于如何估计最优的 \(N(D)\) 配比。

## 1. Kaplan 等人的幂律

Kaplan 等人在 2020 年系统测量了 Transformer 语言模型的损失与 \(N\)、\(D\)、\(C\) 的关系。在模型尺寸、数据量、计算预算依次增大的区间内，他们发现损失可以用幂律近似：

\[
L(N)=\left(\frac{N_c}{N}\right)^{\alpha_N},\qquad
L(D)=\left(\frac{D_c}{D}\right)^{\alpha_D},\qquad
L(C)=\left(\frac{C_c}{C}\right)^{\alpha_C},
\]

其中 \(N_c,D_c,C_c\) 是拟合常数，\(\alpha_N,\alpha_D,\alpha_C\) 是正的指数。直观地说，把参数量扩大为原来的 \(2^k\) 倍，损失下降的量是固定的百分比，而不是固定的绝对数值；因此在对数坐标下，这些曲线近似为直线。

Kaplan 等人的结论之一是：在固定计算预算下，**大部分预算应该用于增大模型参数，而不是同比例增加数据**。他们估计的最优分配大约是 \(N_{\text{opt}}\propto C^{0.73}\)、\(D_{\text{opt}}\propto C^{0.27}\)。这意味着当计算量增加 10 倍时，模型参数应该增加约 5 倍多，而训练 token 只增加约 2 倍。这个结论深刻影响了早期的大模型训练：GPT-3 有 1750 亿参数，但训练 token 约为 3000 亿，平均每个参数不到 2 个 token。

## 2. 计算量估算：为什么是 \(6ND\)

对一个有 \(N\) 个参数、使用自回归目标的 Transformer，处理一个 token 的前向计算大致需要对每个参数做一次乘法和一次加法，约为 \(2N\) FLOPs。反向传播需要计算对输入和对权重的梯度，计算量约为前向的两倍，即 \(4N\) FLOPs。因此一个 token 的前向加反向约为 \(6N\) FLOPs，训练 \(D\) 个 token 的总计算量近似为

\[
C \approx 6ND.
\]

这个近似忽略了注意力中与序列长度平方相关的项、嵌入层查表、LayerNorm 等相对较小的开销；它适用于模型维度较大、序列长度不是极端长的常见预训练配置。对于长上下文训练或小模型大 batch，这个公式会低估或高估，需要结合具体架构修正。

举一个数值例子：若 \(N=7\times10^9\)、\(D=2\times10^{12}\)，则

\[
C \approx 6 \times 7\times10^9 \times 2\times10^{12}
= 8.4\times10^{22}\ \text{FLOPs}.
\]

这也是为什么万亿 token 级预训练通常对应 \(10^{23}\) FLOPs 量级的计算预算。反过来，若给定预算 \(C\)，并知道最优的 \(D/N\) 比例，就能解出最优参数量。

## 3. Chinchilla 的修正：参数与数据应同步扩展

Hoffmann 等人 2022 年的工作（Chinchilla）重新做了更大范围的拟合和更严格的控制，得到与 Kaplan 不同的结论：在计算最优的配比下，参数量 \(N\) 和训练 token 数 \(D\) 应当近似**等比例**增长，即

\[
N_{\text{opt}} \propto C^{0.5},\qquad D_{\text{opt}} \propto C^{0.5}.
\]

把 \(D = r N\) 代入 \(C\approx 6ND\)，可得

\[
N_{\text{opt}} \approx \sqrt{\frac{C}{6r}},\qquad
D_{\text{opt}} \approx \sqrt{\frac{rC}{6}},
\]

其中 \(r=D/N\) 是在该拟合下近似固定的数据参数比。Chinchilla 的经验结果给出 \(r\approx 20\)，即大约每个参数配 20 个训练 token。这个数字常被当作经验法则使用，但它来自特定数据分布与拟合区间，不应当当作对所有模型和任务都成立的定律。

Chinchilla 自己的模型配置正是这一结论的产物：70B 参数、1.4T token，平均每参数 20 token；它使用的训练计算量与 280B 参数、300B token 的 Gopher 大致相当，却在多项语言理解基准上取得了更好的结果，同时因为推理时模型更小，部署也更便宜。这个对比直观地说明：**在固定训练算力下，把模型减小、把数据加多，可能比一味堆参数更划算。**

用手算例子感受一下：若预算 \(C=10^{23}\) FLOPs，取 \(r=20\)，则

\[
N_{\text{opt}}\approx \sqrt{\frac{10^{23}}{120}}
\approx 2.9\times10^{10},
\qquad
D_{\text{opt}}\approx 20N_{\text{opt}}\approx 5.8\times10^{11}.
\]

也就是大约 290 亿参数、5800 亿 token。实际项目还要结合推理成本、可用数据量、并行效率与评测目标来调整，29B 只是这个简化公式下的参考点，不是“必须训练 29B”。

## 4. 推理成本与数据受限

Scaling Laws 讨论的是**训练**计算的最优分配，但模型上线后通常要处理大量请求。训练是一次性成本，推理是持续成本；对于 QPS 很高的应用，一个小模型多服务几个月，可能比大模型节省更多总成本。因此在部署场景中，选择比训练最优更小的模型、使用更多 token 训练，往往是合理的。这也是 Chinchilla 之后“小模型 + 大数据 + 长训练”成为常见路线的原因之一。

另一个现实约束是数据墙。高质量公开文本的增长速度跟不上算力增长，重复训练同一批数据会降低收益，甚至可能让模型过拟合或记忆数据。面对数据受限，常见思路包括：更严格地清洗与去重、使用多语言与代码数据、用教师模型生成合成数据、进行蒸馏，以及在训练后期退火时重复部分高质量数据。这些方法都有代价：合成数据可能引入分布偏差，重复数据的收益会递减，因此 Scaling Laws 的简单幂律外推在数据饱和区间可能失效。

## 5. 局限与正确使用方式

Scaling Laws 是经验拟合，不是从第一性原理推导出的定理。它的指数和常数依赖于模型架构、分词器、数据分布、优化器、序列长度和训练超参；在不同区间外推，尤其是跨越数量级时，需要保持谨慎。损失下降也不等于下游能力同比例提升：某些下游任务与困惑度相关性较高，而数学、代码、指令遵循等能力往往需要后训练与专门评测。

实际使用 Scaling Laws 时，通常只在小规模实验上拟合，再外推到目标规模；但小规模实验的最优学习率、batch size 等配置未必适合大模型，所以需要同时考虑超参数随规模变化的趋势。Chinchilla 之后的工作也指出，最优配比会随推理预算、数据质量和训练目标变化。把 Scaling Laws 当作**预算规划与实验设计的起点**，而不是替代实际验证的保证，是更稳妥的态度。

## 参考资料

1. Kaplan, J. et al. *Scaling Laws for Neural Language Models*. 2020. arXiv:2001.08361. https://arxiv.org/abs/2001.08361
2. Hoffmann, J. et al. *Training Compute-Optimal Large Language Models*. NeurIPS 2022. arXiv:2203.15556. https://arxiv.org/abs/2203.15556
3. Brown, T. B. et al. *Language Models are Few-Shot Learners*. NeurIPS 2020. arXiv:2005.14165. https://arxiv.org/abs/2005.14165
4. Rae, J. W. et al. *Scaling Language Models: Methods, Analysis & Insights from Training Gopher*. 2021. arXiv:2112.11446. https://arxiv.org/abs/2112.11446
