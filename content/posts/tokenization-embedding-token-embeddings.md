---
title: "Token Embedding、Embedding 矩阵与 Weight Tying"
date: 2026-12-27T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "解释 Token Embedding 的查表本质、LM Head 的矩阵形式，以及 Weight Tying 在参数量、梯度与训练中的取舍。"
summary: "Embedding 矩阵把离散 token ID 变成连续向量，输出层再把隐藏状态映射回词表 logits。本文推导查表与 one-hot 矩阵乘法的等价性，讨论 Weight Tying 的收益与代价，并给出可直接运行的 PyTorch 示例。"
categories: ["Tokenization & Embedding"]
tags: ["Embedding", "Weight Tying", "LM Head", "PyTorch"]
series: ["Tokenizer 与表示"]
weight: 40
ShowToc: true
math: true
---

> Tokenizer 把文本变成了整数，而 Embedding 矩阵把这些整数变成可微的向量。输入查表与输出分类看似两件事，却在 Weight Tying 中共享同一张矩阵。

## 1. Token Embedding 的作用

经过分词后，文本是一串离散的 token ID。ID 本身没有大小和距离含义，神经网络需要把每个 ID 映射为一个 \(d\) 维连续向量，这个映射就是 Token Embedding。设词表大小为 \(V\)，嵌入矩阵为

\[
E\in\mathbb{R}^{V\times d},
\]

那么第 \(i\) 个 token 的向量 \(e_i\) 就是 \(E\) 的第 \(i\) 行。一句话的 token 序列会被堆叠成形状 \(T\times d\) 的输入矩阵，再送入 Transformer。嵌入层通常是可训练参数，从随机初始化开始，随语言模型目标一起更新；也可以加载预训练向量初始化，或在大模型迁移时冻结。训练完成后，共现语境相近的 token 往往在向量空间中更接近，但相似度并不是 tokenizer 赋予的，而是训练目标塑造的。

不要小看这一层的参数量：它等于 \(Vd\)。以 GPT-2 small 为例，词表约 50,257、隐藏维度 768，仅输入嵌入矩阵就有约 3,860 万参数；模型总参数约 1.24 亿，这一张表占了近三成。词表越大、维度越高，嵌入矩阵越可观，这也是大词表模型必须认真考虑 Weight Tying 的原因。

## 2. 查表等价于 one-hot 矩阵乘法

设第 \(i\) 个 token 的 one-hot 行向量为 \(o_i^\top\in\{0,1\}^{V}\)，则它的嵌入向量可以写成

\[
e_i=o_i^\top E.
\]

把序列中每个位置的 one-hot 向量堆成矩阵 \(O\in\{0,1\}^{T\times V}\)，整个序列的嵌入就是 \(X=OE\)。这个视角说明了三件事：

1. **数学上**，Embedding 层是一个没有偏置、没有非线性的线性层，权重正是 \(E\)。
2. **计算上**，不需要真的构造 \(O\) 再做矩阵乘法。one-hot 乘法中有大量零乘加，直接按 ID 取行只需 \(O(Td)\) 的读取，而稠密乘法是 \(O(TVd)\)。
3. **梯度上**，某个 token 没有出现在当前批次中，它对应的行就收不到数据梯度；只有被查到的行会累加来自各位置的梯度。这也是嵌入层常被视为稀疏更新参数的原因。

输出层则是相反方向的映射。设第 \(t\) 个位置的隐藏状态为 \(h_t\in\mathbb{R}^{d}\)，LM Head 计算词表上的 logits：

\[
z_t = h_t W^\top + b, \qquad W\in\mathbb{R}^{V\times d},\ b\in\mathbb{R}^{V},
\]

经过 softmax 得到下一个 token 的分布：

\[
P(x_{t+1}=i\mid h_t)=\frac{\exp(h_t^\top w_i+b_i)}{\sum_{j=1}^{V}\exp(h_t^\top w_j+b_j)}.
\]

其中 \(w_i\) 是 \(W\) 的第 \(i\) 行，\(b_i\) 是第 \(i\) 类偏置。注意 \(W\) 的形状同样是 \(V\times d\)，与输入嵌入 \(E\) 完全一致；这为共享权重提供了直接的结构基础。

## 3. Weight Tying：输入嵌入与输出投影共享矩阵

Weight Tying 指让 LM Head 的权重矩阵与输入嵌入矩阵相同，即令 \(W=E\)，于是每个输出类别向量 \(w_i\) 就等于输入侧的 token 向量 \(e_i\)。这不是把两份矩阵初始化成相同数值，而是让模型只保留一份参数，在优化过程中也始终是同一份。

若不共享，且输出层带偏置，参数规模约为

\[
\text{untied}: 2Vd+V, \qquad \text{tied}: Vd+V.
\]

共享直接省下 \(Vd\) 个权重：GPT-2 small 省下约 3,860 万参数；若词表为 128K、维度为 4096，单个矩阵约 5.24 亿参数，不共享的两块合计约 10.5 亿，而共享只需约 5.24 亿。除了权重本身，共享还减少梯度和优化器状态占用的显存。输出偏置 \(b\) 通常仍然独立，可以吸收 token 的先验频率，但这不是硬性要求，很多模型直接省略输出偏置。

Weight Tying 的动机不只是省参数。Press 与 Wolf 在 2017 年系统研究了用输出嵌入作为输入嵌入的做法，发现它在减少参数的同时能改善多个语言建模任务的困惑度；Inan 等人也提出共享词向量与分类器权重，并从损失函数角度给出解释。直观上，同一行向量在输入侧学到“这个 token 如何被上下文表示”，在输出侧学到“什么隐藏状态应该预测它”，共享让两侧的统计信息互相补充，起到正则化和提高数据效率的作用。

代价是表示约束更强。输入嵌入更关心上下文相似性，输出分类权重更关心类别可分性，共享会迫使二者共用同一个几何空间；在数据充足、模型容量大的场景下，取消共享可能带来更大的灵活性，代价是参数与显存增加。此外，如果输入侧和输出侧需要不同的缩放、权重衰减或冻结策略，共享也会把它们绑在一起。因此 tied 与 untied 没有绝对优劣，需要结合模型规模、词表大小、数据量和配置目标来判断。

## 4. PyTorch 实现：查表、投影与共享参数

下面用一个小模型同时验证三件事：查表与 one-hot 矩阵乘法结果一致；权重共享时两处指向同一个 `Parameter`；反向传播时输入侧与输出侧的梯度累加到同一张量。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
V, d, B, T = 100, 16, 2, 5

class TinyLM(nn.Module):
    def __init__(self, vocab_size, d_model, tie=True):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie:
            # 共享同一个 Parameter，而不是复制数值
            self.lm_head.weight = self.embed.weight

    def forward(self, ids):
        x = self.embed(ids)        # (B, T, d)
        logits = self.lm_head(x)   # (B, T, V)
        return x, logits

ids = torch.randint(0, V, (B, T))
tied = TinyLM(V, d, tie=True)
untied = TinyLM(V, d, tie=False)

# 1) 查表 == one-hot 矩阵乘法
one_hot = F.one_hot(ids, num_classes=V).float()  # (B, T, V)
assert torch.allclose(tied.embed(ids), one_hot @ tied.embed.weight)

# 2) 两个模块共享同一个参数对象
assert tied.lm_head.weight is tied.embed.weight
print("tied params:  ", sum(p.numel() for p in tied.parameters()))
print("untied params:", sum(p.numel() for p in untied.parameters()))
# 输出：tied params: 1600；untied params: 3200

# 3) 一次反向传播后，两侧梯度落在同一张表上
_, logits = tied(ids)
loss = F.cross_entropy(logits.flatten(0, 1), ids.flatten())
loss.backward()
assert tied.embed.weight.grad is tied.lm_head.weight.grad
```

在示例的 \(V=100,d=16\) 下，共享模型只有 \(100\times16=1600\) 个参数，未共享模型有两份矩阵共 3200 个参数。代码中 `lm_head.weight = embed.weight` 是真正的参数绑定；如果改用 `lm_head.weight.data.copy_(embed.weight.data)`，只是拷贝了初始数值，两个参数之后会独立更新，梯度也不会汇合，这在实现和加载检查点时要特别小心。

## 5. 初始化、缩放与输出偏置

Weight Tying 并没有规定嵌入矩阵必须如何初始化，但实现时需要保持尺度一致。原始 Transformer 论文会把 token embedding 乘以 \(\sqrt{d_{\text{model}}}\) 再与位置编码相加；GPT-2 源码对权重采用均值为 0、标准差为 0.02 的正态初始化，并对残差投影按层数缩放。不同模型有各自配套的归一化与初始化方案，不能把某个常数当成普适规则。

共享权重时，输入侧和输出侧对同一矩阵的尺度尤其敏感：若只在输入侧乘一个缩放系数，隐藏状态和输出 logits 都会随之变化；若对共享矩阵做权重衰减或冻结，LM Head 也会被一起影响。若需要把输入嵌入与输出投影区别对待（例如只微调输出层，或对二者使用不同学习率），应改用 untied 结构，而不是在共享参数上叠加两套优化规则。

输出偏置 \(b\) 是另一处需要明确的细节。它只增加 \(V\) 个参数，却能让模型用较少的隐藏维度表达 token 频率偏差；BERT 的 MLM 输出头就带有独立偏置，而一些自回归模型使用无偏置的 LM Head。无论是否加偏置，都不影响 Weight Tying 本身共享的是矩阵 \(W=E\) 这一事实。

## 6. 真实模型中的 tied 与 untied

GPT-2 使用 Weight Tying：在 Hugging Face 的实现中，`tie_word_embeddings=true`，`lm_head.weight` 与 `transformer.wte.weight` 绑定。BERT 同样共享输入词嵌入与 MLM 输出投影权重，但它的 MLM head 在投影前还有一层 dense 变换、激活与 LayerNorm，共享的是最后的 decoder 权重，偏置仍独立。

Llama 系列则通常选择 untied：常见 Llama 2/3 配置中 `tie_word_embeddings=false`，输入嵌入和 LM Head 是两份独立矩阵。这样做的动机包括给大模型更多容量和表示自由度，但并非所有 Llama 变体都必然如此，部分较小尺寸或后续版本可能不同，实际使用时应直接查看模型 `config.json` 中的 `tie_word_embeddings`，并核对权重命名与形状，而不能只凭模型家族名称推断。

从工程角度看，Weight Tying 是“参数效率”与“表示自由度”之间的一次明确取舍。它让 GPT-2、BERT 这类模型在有限参数下获得更好的数据效率；而当代大模型在词表扩大、训练数据增加的背景下，也常选择独立输出矩阵以换取更大的模型容量。理解这张矩阵是否共享，既有助于读懂模型参数量，也能避免在微调、冻结参数和加载检查点时犯下隐蔽的错误。

### 参考资料

1. Press, Wolf. *Using the Output Embedding to Improve Language Models*. EACL 2017. arXiv:1608.05859. https://arxiv.org/abs/1608.05859
2. Inan, Khosravi, Socher. *Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling*. ICLR 2017. arXiv:1611.01462. https://arxiv.org/abs/1611.01462
3. Vaswani et al. *Attention Is All You Need*. NeurIPS 2017. arXiv:1706.03762. https://arxiv.org/abs/1706.03762
4. Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019. arXiv:1810.04805. https://arxiv.org/abs/1810.04805
5. Radford et al. *Language Models are Unsupervised Multitask Learners*. 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
6. Hugging Face. *Transformers Documentation: Llama*. https://huggingface.co/docs/transformers/model_doc/llama
