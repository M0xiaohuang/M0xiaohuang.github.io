---
title: "Logits 与 Language Modeling Head：从隐藏状态到词表概率"
date: 2026-12-29T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "解释 logits 与 Language Modeling Head 的形状变换、softmax 与交叉熵，比较训练和推理时的计算差异，并讨论 weight tying 与大词表开销。"
summary: "追踪隐藏状态 [B,S,d] 经 LM head 投影为 [B,S,V] logits 再转成词表概率的过程，说明训练时所有位置的交叉熵、推理时只取最后位置的原因，结合 GPT-2、LLaMA 讨论权重绑定与大词表的显存计算成本。"
categories: ["Transformer Architecture"]
tags: ["Logits", "LM Head", "Softmax", "交叉熵", "Weight Tying"]
series: ["Transformer 架构"]
weight: 70
ShowToc: true
math: true
---

经过最后一层 Transformer Block 和 final norm，我们得到的仍是一串连续向量 \(H\in\mathbb{R}^{B\times S\times d}\)，而不是词表上的概率。要把“第 \(t\) 个位置的隐藏状态”变成“下一个 token 是谁”，需要 **Language Modeling Head（LM head）**。本文讨论 logits 的定义、形状变换、训练与推理时的不同用法，以及大词表带来的真实开销；主干数据流可参考 [Transformer 整体架构](/posts/transformer-overall-architecture/)。

## 1. Logits 是什么

对位置 \(t\) 的隐藏向量 \(h_t\in\mathbb{R}^{d}\)，LM head 用一个线性层把它映射到整个词表：

\[
z_t = W h_t + b,
\qquad
W\in\mathbb{R}^{V\times d},\quad b\in\mathbb{R}^{V},
\]

其中 \(V\) 是词表大小。\(z_t\in\mathbb{R}^{V}\) 的每个分量 \(z_{t,v}\) 就是词表第 \(v\) 个 token 的 **logit**。对批量隐藏状态 \(H\)，按行向量约定写成

\[
Z = H W^\top + \mathbf{1}b^\top,
\qquad
H\in\mathbb{R}^{B\times S\times d},\
Z\in\mathbb{R}^{B\times S\times V}.
\]

在 PyTorch 中，`nn.Linear(d, V, bias=False)` 的权重正是 \(W\)，形状为 \([V,d]\)；输入 \([B,S,d]\) 时，它对最后一维做线性变换，输出 \([B,S,V]\)。

Logits 是 softmax 之前的**未归一化分数**：它们可以是负数，也可以任意大，本身不是概率，相加也不等于 1。由于 softmax 具有平移不变性——给所有 logits 加上同一个常数不改变输出概率——真正有意义的往往是不同 token 之间的相对差异。名字“logit”来自统计学中的 log-odds 概念，但在深度学习中通常就指“进入 softmax 之前的打分”。

## 2. 从 logits 到词表概率

在位置 \(t\)，模型用 softmax 把 \(V\) 个 logits 转成概率分布：

\[
p_{t,v} =
\frac{\exp(z_{t,v})}
{\sum_{u=1}^{V}\exp(z_{t,u})},
\qquad
\sum_{v=1}^{V}p_{t,v}=1.
\]

在 Decoder-only 的因果语言模型中，位置 \(t\) 的隐藏状态只能看见 \(1,\dots,t\)，因此它预测的是位置 \(t+1\) 的 token。整段序列的输出就是每个位置上的一个词表分布。

直接按上式取指数可能溢出：如果某个 logit 是 1000，\(\exp(1000)\) 在浮点数中会变成无穷大。实际实现会先减去该行的最大值：

\[
p_{t,v} =
\frac{\exp(z_{t,v}-m_t)}
{\sum_{u=1}^{V}\exp(z_{t,u}-m_t)},
\qquad
m_t=\max_u z_{t,u}.
\]

这与原式数学等价，但计算上稳定得多。PyTorch 的 `F.softmax` 和 `F.cross_entropy` 内部都采用了对数求和指数技巧；训练时直接把 logits 交给交叉熵损失通常比“先 softmax 再取 log”更稳定，也避免重复计算。

## 3. 训练：所有位置一起计算交叉熵

训练语言模型时，输入是 `input_ids`，形状为 \([B,S]\)，模型对每个位置都输出 logits \(Z\in[B,S,V]\)。由于位置 \(t\) 预测的是下一个 token，目标序列要相对输入右移一位：

\[
\text{输入} = [x_0,x_1,\dots,x_{S-1}],
\qquad
\text{位置 }t\text{ 的目标} = x_{t+1}.
\]

如果目标序列长度为 \(S\)，则最后位置没有下一个 token 可预测，通常裁掉。设有效 token 总数为 \(N\)，交叉熵损失为

\[
\mathcal{L} =
-\frac{1}{N}
\sum_{b=1}^{B}\sum_{t=0}^{S-2}
\log p_{b,t,\;x_{t+1}}.
\]

由于因果掩码保证每个位置不能看见未来，所有位置的损失可以在一次前向中并行计算，不需要像 RNN 那样逐步展开。填充位置通常把标签设为 `-100`，PyTorch 的 `ignore_index=-100` 会把它们排除在损失和梯度之外。这里最常见的 bug 是标签移位错误：若把位置 \(t\) 的 logits 与输入 \(x_t\) 对齐，模型就变成了“从当前 token 预测当前 token”的副本任务，损失会异常低，但生成时毫无用处。

## 4. 推理：为什么只需要最后一个位置

生成时，给定提示 \(x_{0:S-1}\)，我们只需要知道下一个 token 的分布，因此只需要最后一个位置的 logits：

\[
H[:,S-1,:]\in[B,d]
\quad\xrightarrow{\text{LM head}}\quad
Z[:,S-1,:]\in[B,V].
\]

Prefill 阶段会把提示并行送进模型，计算所有位置的隐藏状态；即使某层只需要最后位置，通常也会先得到整段隐藏状态，再只对最后一个位置调用 LM head，从而省掉 \([B,S,V]\) 的投影与 softmax。严格来说，如果模型实现允许，也可以只投影最后一个隐藏向量。

进入逐 token 解码后，每步只为新生成的 token 计算隐藏状态，LM head 的输入是 \([B,1,d]\)，输出是 \([B,1,V]\)，再取 `[:, -1, :]` 得到 \([B,V]\)。这也解释了为什么 KV Cache 对大模型推理如此重要：LM head 每步只处理一个新位置，但注意力必须读取全部历史 K/V；相关系统优化见 [推理部署专题](/topics/inference-deployment/)。当然，训练阶段和某些需要同时评估多个候选位置的算法，仍可能对多个位置计算 logits，但这属于不同的使用场景。

## 5. Weight tying：共享输入嵌入与输出层

输入侧有一个 token 嵌入矩阵 \(E\in\mathbb{R}^{V\times d}\)，它把 token ID 映射成 \(d\) 维向量；输出侧的 LM head 有一个形状同为 \([V,d]\) 的矩阵 \(W\)，它计算每个 token 的分数。直觉上，两者都在描述“词表中的某个 token 与隐藏空间的关系”，因此可以令

\[
W=E,
\qquad
z_t = E h_t.
\]

这就是 **weight tying（权重绑定）**。它最直接的好处是减少参数：当 \(V=128{,}256\)、\(d=4096\) 时，单独一个输出矩阵就有约 \(5.25\) 亿参数，共享后可省掉这份存储。对小模型来说，这还避免了输入嵌入和输出映射各自学习一套词表几何，可能带来正则化与泛化收益；Press 和 Wolf 在 2017 年的工作中报告了共享输出嵌入与输入嵌入的经验收益。需要注意，绑定并非没有代价：输入嵌入的梯度会同时来自“查表”和“预测”两个任务，是否划算取决于模型规模与训练目标。

在现代 LLM 中，绑定并不是统一规则。**GPT-2 的公开实现**将 `lm_head` 的权重与 token 嵌入 `wte` 绑定，且输出层不带偏置；而 **LLaMA 系列通常不绑定**，LM head 是一个独立的无偏置线性层 `d -> V`。因此不能笼统地说“所有 Transformer 都共享词嵌入”。输入嵌入的具体设计可参考 [Tokenizer 与嵌入专题](/topics/tokenization-embedding/)。

## 6. 大词表的显存与计算成本

当词表达到十万级，logits 张量会成为一笔不可忽视的开销。其元素个数为 \(B\times S\times V\)。取 \(B=4\)、\(S=2048\)、\(V=128{,}256\)，用 BF16/FP16 存储（每个元素 2 字节）：

\[
M_{\mathrm{logits}}
=4\times 2048\times 128{,}256\times 2
=2{,}101{,}346{,}304\ \text{字节}
\approx 1.96\ \mathrm{GiB}.
\]

如果使用 FP32，则约为 3.91 GiB；这还只是 logits 本身，训练时保存反向传播所需的中间量、对 logits 做 softmax 或计算损失还会继续增加占用。对 \(B=1\)、\(S=4096\)、\(V=128{,}256\) 的单条长序列，logits 同样约为 0.98 GiB，说明它与 \(B\times S\) 成正比，而不只是“词表大一点”那么简单。

计算量方面，LM head 的矩阵乘是 \([B S,d]\times[d,V]\)，按乘加计 2 次浮点运算，前向成本约为

\[
2\times B\times S\times d\times V.
\]

在上面的 \(B=4,S=2048,d=4096,V=128{,}256\) 配置下，这一项约为 \(8.6\times 10^{12}\) 次浮点运算，即约 8.6 TFLOPs；这不仅是一次投影的算力，也是反向传播中梯度计算的主要来源之一。工程上常通过分块计算交叉熵、把线性投影与损失融合、避免同时物化完整概率矩阵等方式降低峰值显存；但 logits 的语义不变——它仍是每个位置对整个词表的打分。

相比之下，单步解码时 logits 只有 \([B,1,V]\)，对 \(B=8\)、\(V=128{,}256\)、FP16 而言约 1.96 MiB，通常不是主要瓶颈；真正的成本集中在大批量的训练和长提示的 prefill。

## 7. PyTorch 实现

下面把 LM head、标签移位的交叉熵、权重绑定和推理时的最后位置切片放在一起：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LMHead(nn.Module):
    def __init__(self, d_model, vocab_size, embedding_weight=None):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size, bias=False)
        if embedding_weight is not None:
            assert embedding_weight.shape == (vocab_size, d_model)
            self.proj.weight = embedding_weight  # weight tying

    def forward(self, hidden):                    # hidden: [B, S, d]
        return self.proj(hidden)                  # [B, S, V]

def causal_lm_loss(hidden, input_ids, head, ignore_index=-100):
    # hidden 与 input_ids 在位置维度上一一对齐
    logits = head(hidden)                         # [B, S, V]
    # 位置 t 预测 input_ids[:, t+1]
    loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        input_ids[:, 1:].reshape(-1),
        ignore_index=ignore_index,
    )
    return loss, logits

def next_token_logits(last_hidden, head):
    # last_hidden: [B, 1, d]，只包含最后一个位置
    return head(last_hidden)[:, -1, :]            # [B, V]

B, S, d, V = 2, 8, 512, 32000
embedding = nn.Embedding(V, d)
head = LMHead(d, V, embedding_weight=embedding.weight)
hidden = torch.randn(B, S, d)
input_ids = torch.randint(0, V, (B, S))
loss, logits = causal_lm_loss(hidden, input_ids, head)
last_logits = next_token_logits(hidden[:, -1:], head)
probs = torch.softmax(last_logits, dim=-1)        # [B, V]
```

需要再次强调切片关系：`logits[:, :-1, :]` 对应位置 \(0,\dots,S-2\)，标签是 `input_ids[:, 1:]`，即位置 \(1,\dots,S-1\)。若训练数据已经预先做了移位，就不应再切一次。绑定权重时，`embedding.weight` 的形状是 \([V,d]\)，与 `nn.Linear(d, V)` 的权重形状一致，因此可以直接赋值；之后优化器更新的是同一份参数。

## 8. 真实模型的输出层

- **GPT-2**：词表大小为 50,257；隐藏状态先经过 final LayerNorm，再由无偏置线性层投影到 50,257 维 logits。公开实现中输出矩阵与 token 嵌入共享权重，因此输出层不额外占用一份 \([V,d]\) 参数。
- **LLaMA / Llama 2**：词表大小为 32,000（官方配置），7B 模型 \(d=4096\)；final RMSNorm 之后接独立的无偏置线性层 `d -> 32000`，不绑定输入嵌入。仅输出层就有 \(4096\times 32000=131{,}072{,}000\) 个参数，约占 7B 总参数的 2%。
- **Llama 3 8B**：词表扩大到 128,256，\(d=4096\)；不绑定权重时，LM head 单独约有 \(4096\times 128{,}256\approx 5.25\) 亿参数，已经接近 8B 模型的 6.6%。这直观说明了词表大小如何直接影响输出层的参数、logits 显存和计算量。

所以，LM head 并不是一个可以忽略的“最后一步”：它决定了模型如何把连续表示离散化为词表选择，也在很大程度上影响大词表模型的参数量与峰值显存。训练目标与优化细节可继续阅读 [LLM 训练专题](/topics/llm-training/)；隐藏状态如何经由归一化得到，则见 [残差、LayerNorm 与 RMSNorm](/posts/transformer-residual-norm-block/)。

## 参考资料

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. *Attention Is All You Need*. 2017. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
2. Ofir Press, Lior Wolf. *Using the Output Embedding to Improve Language Models*. 2017. [https://arxiv.org/abs/1608.05859](https://arxiv.org/abs/1608.05859)
3. Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. 2019. [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
4. Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, et al. *Language Models are Few-Shot Learners*. 2020. [https://arxiv.org/abs/2005.14165](https://arxiv.org/abs/2005.14165)
5. Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023. [https://arxiv.org/abs/2307.09288](https://arxiv.org/abs/2307.09288)
6. Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, et al. *The Llama 3 Herd of Models*. 2024. [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)
