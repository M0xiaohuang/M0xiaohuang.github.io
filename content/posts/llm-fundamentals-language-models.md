---
title: "语言模型与下一 Token 预测：从 NLP 到 LLM"
date: 2026-12-24T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 NLP 任务、链式法则与最大似然出发，讲清语言模型如何用下一 Token 预测完成训练与生成。"
summary: "语言模型把一段文本的概率分解为逐 token 的条件概率乘积。本文从链式法则推导自回归分解，手算条件概率，解释对数似然、teacher forcing 与并行训练，并讨论下一 token 预测的能力与局限。"
categories: ["LLM Fundamentals"]
tags: ["语言模型", "下一 Token 预测", "自回归", "Transformer", "LLM"]
series: ["LLM 入门"]
weight: 20
ShowToc: true
math: true
---

自然语言处理（Natural Language Processing, NLP）研究如何让计算机处理和理解人类语言，机器翻译、文本分类、信息抽取、问答和对话都是它的研究对象。语言模型（Language Model, LM）是这一领域中的一个基础任务：给一段 token 序列打分，估计它出现的概率。这个概率既可以用来区分通顺与别扭的句子，也可以配合解码策略生成新文本。早期统计语言模型以 n-gram 为代表，只根据前 \(n-1\) 个词预测下一个词；2003 年，Bengio 等人用神经网络联合学习词表示与条件概率，奠定了神经语言模型的基本形式。

今天的大语言模型（Large Language Model, LLM）通常指参数规模达到数十亿甚至更多、在超大规模语料上训练的 Transformer 解码器语言模型。它与“为每个下游任务单独设计模型”的传统做法不同：同一个下一 token 预测目标训练出的模型，可以通过提示完成翻译、摘要、代码生成等大量任务。理解 LLM，首先要理解这个看似简单却贯穿始终的训练目标。

## 从文本到 token 序列

模型不直接处理原始字符串。分词器（tokenizer）先把文本切成 token，再把每个 token 映射为词表 \(V\) 中的整数编号，词表大小 \(|V|\) 通常在数万到十余万量级。分词与嵌入的细节见 [分词与嵌入专题](/topics/tokenization-embedding/)。一篇长度为 \(T\) 的文本可表示为 \(x=(x_1,\dots,x_T)\)，其中 \(x_t\in V\)。语言模型要刻画的是整个序列的联合概率 \(p(x_1,\dots,x_T)\)。直接为所有序列建表并不可行：若词表大小为 \(50000\)、序列长度为 \(10\)，就有 \(50000^{10}\) 种可能。

## 链式法则与自回归分解

概率论中的链式法则给出如下恒等变换：

\[
p(x_1,\dots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_1,\dots,x_{t-1})=\prod_{t=1}^{T}p(x_t\mid x_{<t}).
\]

这里 \(x_{<t}\) 表示位置 \(t\) 之前的全部 token。该等式对任意联合分布都成立，不需要任何独立性假设。它把一个高维联合分布拆成 \(T\) 个条件分布，每个条件分布只需在给定前缀时输出词表上的一个概率向量。真正的困难在于如何估计这些条件分布：前缀的组合数随 \(t\) 指数增长。n-gram 模型用马尔可夫假设把前缀截断为最近的 \(n-1\) 个词，代价是丢失长距离信息；Transformer 则用因果自注意力让每个位置直接访问整个前缀，再通过多层非线性变换得到条件分布。

按上述分解逐 token 计算的模型称为自回归语言模型（autoregressive LM）。“自回归”意味着模型把自己生成的历史作为下一步的条件输入。GPT、Llama 等主流模型都属于这一类；扩散语言模型等非自回归路线是另一类研究，本文不展开。

## 一次手算：条件概率如何相乘

考虑一个极小的词表，只包含“我、爱、喜欢、讨厌、学习、编程、睡觉”七个 token。下面是一组随手设定的条件概率，仅用于演示：

| 条件 | 下一个 token | 概率 |
| --- | --- | --- |
| 句首 | 我 | 0.2 |
| 我 | 爱 / 喜欢 / 讨厌 | 0.5 / 0.3 / 0.2 |
| 我 爱 | 学习 / 编程 / 睡觉 | 0.3 / 0.5 / 0.2 |
| 我 喜欢 | 学习 / 编程 / 睡觉 | 0.3 / 0.6 / 0.1 |

那么“我 爱 学习”的联合概率为

\[
p(\text{我 爱 学习})=0.2\times 0.5\times 0.3=0.03,
\]

而“我 喜欢 编程”的概率为 \(0.2\times 0.3\times 0.6=0.036\)，模型认为后者略微更可能。表中每一行都只是在给定前缀下对候选续写的局部归一化；若把所有可能的前缀与续写都列全，链式法则保证所有句子的概率之和为 \(1\)。训练语料中出现了某句话，并不要求模型把它的概率推到 \(1\)；模型只需让真实语料的整体似然尽量大。这一组数字也说明：条件概率可以直观理解为“给定前文后，模型在不同续写之间分配的权重”。

## 最大似然与负对数似然

给定训练语料中的序列 \(x\)，语言模型的目标是最大化其对数似然；等价地，最小化负对数似然：

\[
\mathcal{L}(\theta)=-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).
\]

取对数有两个实际原因。第一，概率乘积会下溢。若平均每个 token 的条件概率是 \(0.03\)，长度 \(100\) 的序列概率约为 \(10^{-152}\)，超出双精度浮点数可表示的范围；取对数后变成 \(-350\) 左右的普通数值。第二，对数把乘积变成求和，求导时每个位置的梯度可以直接相加，优化更稳定。由于 \(\log\) 单调递增，最大化似然与最小化负对数似然得到相同的最优参数。这套准则就是最大似然估计（Maximum Likelihood Estimation, MLE）。若目标 token 用 one-hot 分布表示，负对数似然恰好等于真实分布与预测分布之间的交叉熵，具体推导见 [Softmax 与交叉熵](/posts/llm-fundamentals-softmax-cross-entropy/)。

## 训练时并行，生成时逐个

自回归模型在生成时确实一步一步来，但训练时可以并行。对一个长度为 \(T\) 的训练样本，Transformer 的一次前向传播同时算出所有位置的 logits \(z_1,\dots,z_T\)。它不会“偷看答案”：因果掩码（causal mask）让位置 \(t\) 的表示只能依赖 \(x_1,\dots,x_t\)，无法访问后面的 token。于是位置 \(t\) 的输出经过 softmax 后正好是 \(p_\theta(\cdot\mid x_{<t})\)，与真实下一个 token \(x_t\) 计算损失，再把 \(T\) 个位置的损失取平均。

这种训练方式称为 teacher forcing：每个位置的条件始终是数据中的真实前缀，而不是模型自己采样出的前缀。它让 \(T\) 个下一 token 预测在一次前向传播中完成，训练目标与链式法则中的因子一一对应。需要强调，并行的只是序列维度的计算；模型仍然只被要求预测下一个 token，并没有直接预测更远的未来。

训练与推理之间仍存在错位。推理时没有真实前缀，模型必须把自己上一步生成的 token 接回输入；一旦某步采样偏离训练分布，后续条件就落在模型较少见过的区域，误差可能逐步累积，这一现象称为暴露偏差（exposure bias）。Scheduled sampling 等工作尝试在训练中混入模型自身的预测来缓解。另一个工程差异是推理通常分为两阶段：先对整段提示做并行预填充（prefill），再逐 token 解码并复用 KV 缓存，详见 [推理与部署专题](/topics/inference-deployment/)。

## 真实模型中的应用

GPT 系列与 Llama 系列都是典型的自回归解码器模型。GPT-2 展示了在足够大的语料上做下一 token 预测可以学到可迁移的语言能力；GPT-3 进一步表明，参数量达到千亿级后，模型仅凭上下文中的少量示例就能完成许多任务，即 in-context learning。Llama 系列则在开源模型中验证了同一训练目标配合更高效的结构与数据配方，可以训练出数十亿到数百亿参数的强基线。它们在预训练阶段的核心损失都是下一个 token 的交叉熵；指令微调与 RLHF 等后训练阶段会改变模型的输出偏好，但没有改变自回归的分解方式。相关讨论可参考 [LLM 训练专题](/topics/llm-training/) 与 [后训练专题](/topics/post-training/)。

## 局限与边界

下一 token 预测是强大的自监督目标，但它不等于理解与规划。首先，每一步只在给定前缀下选择局部最可能的延续，模型没有内置的全局规划机制；写长文时前后矛盾、做多步算术时中间步骤出错、写代码时看似合理却有 bug，都可能与缺少对完整目标的回溯有关。思维链（chain-of-thought）通过生成中间 token 把部分计算外显，缓解但不能根除这一问题。其次，暴露偏差使训练与推理的条件分布不一致，长序列生成时尤其明显。再次，似然高只表示文本在统计上常见，不表示事实正确或对人类有用；模型可能流畅地生成错误内容，置信度校准也未必良好。最后，上下文窗口、分词器词表和固定计算预算都是硬约束，超出窗口的信息无法被注意力直接访问。理解这些边界，比记住“预测下一个 token”这句口号更重要。后续文章会从 [Softmax 与交叉熵](/posts/llm-fundamentals-softmax-cross-entropy/) 和 [Tensor 与矩阵乘法](/posts/llm-fundamentals-tensor-matmul/) 开始，逐层拆开这个目标的数学与计算细节。

## 参考资料

1. Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed. draft). Stanford University. https://web.stanford.edu/~jurafsky/slp3/
2. Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). A Neural Probabilistic Language Model. *Journal of Machine Learning Research*, 3, 1137–1155. https://www.jmlr.org/papers/v3/bengio03a.html
3. Bengio, S., Vinyals, O., Jaitly, N., & Shazeer, N. (2015). Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks. arXiv:1506.03099. https://arxiv.org/abs/1506.03099
4. Vaswani, A., et al. (2017). Attention Is All You Need. arXiv:1706.03762. https://arxiv.org/abs/1706.03762
5. Brown, T. B., et al. (2020). Language Models are Few-Shot Learners. arXiv:2005.14165. https://arxiv.org/abs/2005.14165
6. Touvron, H., et al. (2023). LLaMA: Open and Efficient Foundation Language Models. arXiv:2302.13971. https://arxiv.org/abs/2302.13971
