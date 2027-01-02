---
title: "高效注意力：Sliding Window、Sparse 与 Linear Attention"
date: 2026-12-30T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "梳理 Sliding Window、Sparse 与 Linear Attention 三类高效注意力：它们如何降低复杂度、怎样影响 KV Cache，以及 Longformer、BigBird、Sparse Transformer 与 Mistral 7B 的取舍。"
summary: "梳理 Sliding Window、Sparse 与 Linear Attention 三类高效注意力：它们如何降低复杂度、怎样影响 KV Cache，以及 Longformer、BigBird、Sparse Transformer 与 Mistral 7B 的取舍。"
categories: ["Advanced Topics"]
tags: ["高效注意力", "Sliding Window", "Sparse Attention", "Linear Attention"]
series: ["高级专题"]
weight: 20
ShowToc: true
math: true
---

> 标准自注意力让每个 token 与所有其他 token 交互，表达能力强，却要付出 \(O(n^2)\) 计算和随长度增长的 KV Cache。高效注意力并不是某一种“更好的注意力”，而是一组在模型容量、感受野、显存和硬件效率之间做交换的设计。本文按局部窗口、稀疏模式和线性化三条路线展开。

## 1.  标准注意力的代价

对长度为 \(n\)、维度为 \(d\) 的序列，标准注意力计算

\[
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,
\]

其中 \(Q,K\in\mathbb{R}^{n\times d_k}\)、\(V\in\mathbb{R}^{n\times d_v}\)。\(QK^\top\) 产生 \(n\times n\) 的分数矩阵，时间与显存分别为 \(O(n^2d)\) 和 \(O(n^2)\)。自回归推理还要缓存每层的历史 \(K,V\)：即使每步只生成一个 token，也必须读取长度随上下文增长的缓存。长度翻倍，注意力计算约变为四倍，KV Cache 约变为两倍。FlashAttention 等 IO 优化能显著提速，但没有改变这一渐近趋势，于是催生了从连接模式入手的近似方法。

## 2.  Sliding Window Attention

### 2.1 思想与计算

Sliding Window Attention（滑动窗口注意力）规定位置 \(i\) 只能注意到距离不超过 \(w\) 的最近 token，即 \(i-w\le j\le i\)。注意力掩码变成带宽为 \(w\) 的带状矩阵，每层计算量降为 \(O(nwd)\)。如果模型共有 \(L\) 层，信息可以通过层与层之间的传递逐步向外扩散：一个位于较深层的 token 可以间接获得大约 \(L\times w\) 范围内的信息，这就是“多层感受野扩展”。因此，单层只看局部，并不等于整个模型只能处理局部。

### 2.2 代表工作：Longformer 与 Mistral 7B

Longformer 将滑动窗口用于长文档编码，并在部分层使用带膨胀（dilated）的窗口，以较小窗口覆盖更大的跨度；同时为任务相关的少数 token 增加全局注意力，例如分类 token 或问答中的问题 token。这样既有 \(O(nw)\) 的局部主干，又保留了全局信息通道。

Mistral 7B 是解码器模型中使用滑动窗口的代表：论文设置窗口 \(w=4096\)，并指出在 32 层堆叠后，理论上信息可以跨越约 131K token。它配合 rolling buffer cache，只保留最近一个窗口的 KV，因此每层缓存大小不随生成长度增长。需要注意，窗口注意力在训练时通常仍按块并行计算；实现若没有专门的滚动缓存或分块内核，速度和显存收益可能小于理论值。

### 2.3 影响与边界

滑动窗口对局部语法、重复模式、代码缩进等很有效，KV Cache 也能被限制在 \(O(wd)\) 每层。但精确的长距离检索会受影响：要找回 10 万 token 前的一个事实，信息必须经过多层反复传递，途中可能衰减或被覆盖。因此，窗口模型常与全局 token、检索增强或混合层搭配使用。

## 3.  Sparse Attention

稀疏注意力不要求每个 token 都看全部位置，而是预先或学习一个稀疏连接图。Child 等人提出的 Sparse Transformer 把注意力分解成多个稀疏步骤，使用步长（strided）模式和固定局部模式。若每个位置只连接约 \(\sqrt{n}\) 个位置，总复杂度可降到 \(O(n\sqrt{n}d)\) 级别；实现上通过特殊的稀疏矩阵内核，避免显式生成完整的 \(n\times n\) 矩阵。

BigBird 则把三种连接组合起来：窗口注意力负责局部上下文，全局 token 负责信息汇聚，随机连接负责缩短任意两个位置之间的路径。论文从理论上说明，这种“局部 + 全局 + 随机”的结构在保持线性复杂度的同时，仍具有图灵完备性和对序列函数的通用逼近能力。Longformer 可看作另一类“局部 + 全局”的稀疏设计，区别在于全局 token 的选择方式和膨胀窗口。

稀疏注意力的关键不只是复杂度公式，还包括模式是否适合硬件。结构化块稀疏、固定步长更容易映射到高效的 GPU kernel；任意不规则稀疏虽然数学上连接更少，却可能因为访存不连续而跑不快。此外，随机连接和固定模式是归纳偏置，模型能否学到任务真正需要的那条长距离边，仍取决于训练数据和模式设计。

## 4.  Linear Attention

### 4.1 核特征映射

线性注意力试图去掉 softmax 对全局归一化的依赖。它用特征映射 \(\phi:\mathbb{R}^{d}\to\mathbb{R}^{d'}\) 近似核函数，把注意力写成

\[
o_i=\frac{\sum_{j\le i}\phi(q_i)^\top\phi(k_j)\,v_j}
{\sum_{j\le i}\phi(q_i)^\top\phi(k_j)}.
\]

若暂时忽略因果掩码，矩阵形式为

\[
\phi(Q)\bigl(\phi(K)^\top V\bigr),
\]

其中 \(\phi(Q)\in\mathbb{R}^{n\times d'}\)、\(\phi(K)\in\mathbb{R}^{n\times d'}\)、\(V\in\mathbb{R}^{n\times d_v}\)。先算 \(\phi(K)^\top V\) 得到 \(d'\times d_v\) 的矩阵，再与 \(\phi(Q)\) 相乘，时间为 \(O(nd'd_v)\)，当 \(d'=d_v=d\) 时为 \(O(nd^2)\)，对序列长度是线性的。Katharopoulos 等人的 Linear Transformers 使用 \(\phi(x)=\operatorname{elu}(x)+1\) 这样的非负特征映射，保证分母为正，并把因果注意力写成累积和。

### 4.2 因果形式：从注意力到循环状态

因果掩码要求位置 \(i\) 只能看见 \(j\le i\)，不能直接做一次全局矩阵乘法。定义前缀状态

\[
S_i=\sum_{j=1}^{i}\phi(k_j)v_j^\top,\qquad
z_i=\sum_{j=1}^{i}\phi(k_j),
\]

则

\[
S_i=S_{i-1}+\phi(k_i)v_i^\top,\qquad
z_i=z_{i-1}+\phi(k_i),
\]

输出为

\[
o_i=\frac{\phi(q_i)^\top S_i}{\phi(q_i)^\top z_i}.
\]

这里 \(S_i\in\mathbb{R}^{d'\times d_v}\)，\(z_i\in\mathbb{R}^{d'}\)。训练时可以用并行扫描在序列维度展开，推理时则像 RNN 一样只维护固定大小的状态，每步更新 \(S\) 和 \(z\)，不需要保存不断增长的 KV Cache。这正是“线性注意力—状态空间模型—线性递归模型”之间的连接点。

### 4.3 优点与局限

线性注意力的优势是长序列扩展性和常数级推理状态：序列越长，相对标准注意力的计算和显存优势越明显。代价是 softmax 的“尖锐选择”能力被核函数近似削弱，模型更难精确复制某个远处 token 或完成细粒度检索；特征映射的维度 \(d'\) 也构成信息瓶颈。实际训练中常需要归一化、门控和良好的初始化来保持稳定。许多现代模型并不完全放弃 softmax，而是把线性递归层与局部注意力层混合，以在效率和质量之间取平衡。

## 5.  对比与选型

| 方法 | 训练计算复杂度 | 推理缓存 | 连接模式 | 主要代价 |
| --- | --- | --- | --- | --- |
| Full Attention | \(O(n^2d)\) | KV 随长度线性增长 | 全连接 | 长序列昂贵 |
| Sliding Window | \(O(nwd)\) | 每层可限制为 \(O(wd)\) | 局部窗口 | 远距离精确检索弱 |
| Sparse Attention | 常见为 \(O(n\sqrt{n}d)\) 或 \(O(n(w+g+r)d)\) | 视实现而定 | 局部 + 全局/随机 | 模式与内核复杂 |
| Linear Attention | \(O(nd^2)\) | 固定大小状态 | 全局但经核近似 | 容量与精确检索受限 |

选型时不能只看渐近复杂度。窗口注意力在现有 GPU 上非常友好，稀疏注意力依赖专用内核，线性注意力则可能需要融合算子才能兑现理论速度。任务也重要：长文档分类可以用局部加全局，精确跨度检索需要保留原始 token 或检索模块，流式生成更看重固定缓存。

## 6.  真实应用与局限

Longformer 和 BigBird 主要出现在长文档理解与编码器模型中；Sparse Transformer 展示了稀疏模式训练长序列生成模型的可行性；Mistral 7B 让滑动窗口进入主流开源解码器；RWKV、RetNet、Griffin 等模型则从线性注意力/递归状态出发，探索常数推理状态，详见[递归 Transformer](/posts/advanced-recurrent-transformers/)。但高效注意力不是免费午餐：近似模式带来容量损失，训练时的稀疏实现与推理时的缓存实现可能不一致，某些任务在短上下文上几乎无损、在需要精确长程依赖时却明显退化。理解“信息能否被保存、能否被准确取回”，比记住某个复杂度公式更重要。

## 参考资料

1. Iz Beltagy, Matthew E. Peters, Arman Cohan. *Longformer: The Long-Document Transformer*. 2020. [arXiv:2004.05150](https://arxiv.org/abs/2004.05150)
2. Manzil Zaheer, Guru Guruganesh, Avinava Dubey, et al. *Big Bird: Transformers for Longer Sequences*. 2020. [arXiv:2007.14062](https://arxiv.org/abs/2007.14062)
3. Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. 2020. [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)
4. Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever. *Generating Long Sequences with Sparse Transformers*. 2019. [arXiv:1904.10509](https://arxiv.org/abs/1904.10509)
5. Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, et al. *Mistral 7B*. 2023. [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)
