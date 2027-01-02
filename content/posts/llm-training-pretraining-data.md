---
title: "预训练全流程：Causal LM、数据清洗、去重与 Packing"
date: 2026-12-29T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 Causal Language Modeling 目标出发，串起预训练数据的清洗、精确与近似去重、Packing、Label Shift 与 Loss Masking，并给出可执行的 PyTorch collator。"
summary: "预训练的目标函数只有下一 Token 预测，但数据质量、去重和样本构造决定了模型真正学到什么。本文梳理从原始语料到训练 batch 的完整流水线，并用代码明确张量形状与跨样本边界的处理。"
categories: ["LLM Training"]
tags: ["预训练", "Causal LM", "数据清洗", "MinHash", "Data Packing"]
series: ["LLM 训练"]
weight: 10
ShowToc: true
math: true
---

预训练（Pretraining）是在大规模无标注语料上优化自监督目标，让模型获得通用语言建模能力。它和微调的区别不在于模型结构，而在于数据规模、目标函数和训练预算。Causal Language Modeling（因果语言建模）是最常见的目标：给定前文，预测下一个 Token。目标看似简单，真正决定效果的往往是三件事：语料是否干净、重复内容是否被处理、每个训练 batch 的监督信号是否构造正确。本文沿着“原始文本到训练 batch”的顺序展开，系统配置可继续阅读 [Batch Size、Micro Batch 与梯度累积](/posts/llm-training-batch-accumulation/) 与 [混合精度训练](/posts/llm-training-mixed-precision/)。

## 1. Causal LM 与训练样本

Causal LM 用链式法则把序列概率分解为：

\[
p_\theta(x_{1:T}) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
\]

训练最小化负对数似然，也就是 Token 级交叉熵：

\[
\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t})
\]

实现时通常把整段 Token ID 同时输入模型，用因果注意力掩码保证位置 \(t\) 只能看见 \(x_{\le t}\) 的位置，再一次并行计算所有位置的 loss。这里没有人工标注：Training Sample 就是一段 Token ID 序列，目标由输入自身构造。序列长度 \(T\) 是重要超参数；实际语料长度不一，需要截断、切分或 Packing，后文会看到这些选择直接改变 batch 的形状和有效监督量。

## 2. 数据来源与清洗

预训练语料通常混合网页、书籍、论文、代码、百科与社区文本。GPT-3 的公开描述给出了一个典型配方：过滤后的 Common Crawl、WebText2、Books1/Books2 和 Wikipedia，按不同采样权重混合，最终训练 300B tokens；T5 则构建了约 750GB 的 C4 语料。来源不同，噪声形态也不同：网页有导航栏、广告和重复模板，代码有自动生成片段，论坛有大量短回复。Data Cleaning 的目标不是把文本变干净这么笼统，而是提高目标分布下的信息密度，并控制垃圾内容、重复和有害文本的比例。

常见清洗步骤包括：语言识别与过滤、基于长度和符号比例的启发式规则、去除模板和样板文字、过滤低质量域名、隐私与有害内容处理，以及用分类器给文档打质量分。T5 的 C4 流程是常被复用的基线：按行处理、丢弃过短或缺少终止标点的行、过滤含禁用词的页面、删除代码样式段落和重复片段。清洗规则会引入偏差，例如过度追求长句可能伤害对话或代码；因此需要保留领域配比，并用验证集损失和小规模消融检查规则是否误伤。数据配比和采样权重同样属于 Data Cleaning 的一部分：网页数量最多，不代表它在每个训练阶段都应占同样的比例。

## 3. 去重：精确与近似

Data Deduplication 的动机有三层：重复文档让模型反复记忆相同字符串，浪费计算预算；高度相似样本会扭曲损失，使模型对模板过拟合；测试集泄漏到训练集还会污染评估。精确去重实现简单：对规范化后的文档或段落计算哈希，只保留首次出现的副本。更彻底的子串级精确去重可以用后缀数组或哈希表找出跨文档的长公共片段，但工程复杂度更高。

网页里更多的是近似重复：同一篇文章被转载、模板只改了日期、导航栏略有差异。此时整篇哈希失效，需要 MinHash LSH。把文档表示成 shingle 集合（例如连续 5-gram 的哈希集合）\(S\)，Jaccard 相似度为：

\[
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
\]

MinHash 用随机哈希函数 \(h\) 取集合中的最小值：\(m(S)=\min_{x\in S}h(x)\)。对随机哈希，有：

\[
\Pr[m(A)=m(B)] = J(A,B)
\]

用 \(k\) 个独立哈希得到长度 \(k\) 的签名，两个文档签名在对应位置相等的比例就是 Jaccard 的估计。直接两两比较仍是平方复杂度；LSH 把签名切成 \(b\) 个 band、每个 band 含 \(r\) 行（\(k=br\)），只要任一带完全相同就进入候选集，再用真实 Jaccard 验证。调整 \(b\)、\(r\) 可以移动相似度阈值，阈值大约在 \(b^{-1/r}\) 附近。Lee 等人在 2021 年系统研究了文档级与子串级去重，发现去重能降低记忆化并改善语言模型表现；今天大规模流水线通常把哈希精确去重、MinHash LSH 近似去重和基准集污染检查组合使用。去重粒度需要谨慎：段落级去重保留更多内容，但更容易漏掉拼装页面；文档级去重更激进，可能删除少量合法引用。

## 4. Packing：把短样本拼满

Tokenizer 之后，语料是变长 Token 序列。若按 batch 内最长序列补 PAD，短样本会浪费大量计算；长度分布很偏时，GPU 利用率会被最长的几条样本拖住。Data Packing 把多个 Training Sample 拼接到固定长度 \(T\)，做到几乎不浪费 Token 位置，同时让序列长度和 batch 形状更稳定。Packing 不是简单拼接，必须处理三个边界问题：

1. 跨样本注意力：后一个样本不能看见前一个样本，否则上下文泄漏，训练目标被污染。标准注意力需要块对角掩码，或使用支持变长序列的 FlashAttention，传入累积序列长度，只计算各段内部的注意力。
2. 位置编码：每个样本应重置 `position_ids`，从 0 开始；否则后一个样本会继承前一个样本的绝对位置，破坏位置分布。
3. 损失边界：全局左移一位后，前一个样本的最后一个 Token 会把后一个样本的第一个 Token 当作预测目标；需要在拼接时把新样本首 Token 的 label 置为 -100，并同样屏蔽 PAD 与提示部分。

Packing 也有代价。标准注意力掩码形状是 \(T\times T\)，显式构造块对角掩码会随 \(T\) 平方增长；变长注意力 kernel 能避免这部分开销，但要求框架和算子支持。拼接后评估时应使用未拼接的原始序列，或在样本边界重置状态。另一个常见问题是拼得太满：固定长度 \(T\) 下，Packing 的样本组合会改变每个优化步看到的文档混合比例，通常需要在构造时打乱样本顺序并固定随机种子。

## 5. Label Shift、Loss Masking 与交叉熵

设输入为 \(x_0,\ldots,x_{T-1}\)，模型输出 logits \(z_t\in\mathbb{R}^V\)，则 \(p_\theta(x_{t+1}\mid x_{\le t})=\operatorname{softmax}(z_t)_{x_{t+1}}\)。Label Shift 指输入与目标错开一位：位置 \(t\) 的 logits 对应位置 \(t+1\) 的标签，因此代码中通常写：

\[
\text{logits}[:, :-1, :] \leftrightarrow \text{labels}[:, 1:]
\]

训练样本中的 labels 与 `input_ids` 对齐，由 collator 统一构造；算 loss 时再左移，可以避免每个模块各自维护一套移位逻辑。Loss Masking 用权重 \(w_t\in\{0,1\}\) 控制哪些位置参与监督：

\[
\mathcal{L} = -\frac{\sum_{t=0}^{T-2} w_t \log p_\theta(x_{t+1}\mid x_{\le t})}{\sum_{t=0}^{T-2} w_t}
\]

预训练通常只屏蔽 PAD 和跨样本边界；指令微调或对话训练还会屏蔽 system、user 等提示部分，只在 assistant 回复上计算 loss。交叉熵在词表维度 \(V\) 上归一化，PyTorch 的 `F.cross_entropy` 接收形状为 \([B\cdot T, V]\) 的 logits 和 \([B\cdot T]\) 的 labels，默认对非 ignore 位置取平均。注意分母是有效 Token 数而不是 padded 长度；如果各 micro-batch 的有效 Token 数不同，日志 loss 和梯度累积都要按 Token 数加权，否则会偏向短样本或高 PAD 比例的 batch。

## 6. 构造 batch：PyTorch collator

下面给出一个简化但可运行的 `PackedCausalCollator`。每个样本是 `(ids, labels)`，已包含 EOS，提示位置的 label 已设为 -100。collator 把多个样本拼到 `max_len`，返回 `input_ids: [B, T]`、`labels: [B, T]`、`position_ids: [B, T]` 和块对角因果 `attention_mask: [B, T, T]`；模型输出 `logits: [B, T, V]`，loss 函数完成移位与屏蔽。

```python
import torch
import torch.nn.functional as F

IGNORE = -100

def build_sample(prompt_ids, answer_ids, eos_id, max_len):
    ids = (prompt_ids + answer_ids + [eos_id])[:max_len]
    labels = ([IGNORE] * len(prompt_ids) + answer_ids + [eos_id])[:len(ids)]
    return torch.tensor(ids), torch.tensor(labels)

class PackedCausalCollator:
    def __init__(self, pad_id, max_len):
        self.pad_id = pad_id
        self.max_len = max_len

    def __call__(self, samples):
        ids, labels, pos, seg = [], [], [], []
        for seg_id, (x, y) in enumerate(samples):
            if ids and len(ids) + len(x) > self.max_len:
                break  # 生产实现应把溢出的样本放回队列
            y = y.tolist()
            if ids:
                y[0] = IGNORE  # 防止前一样本末 token 预测新样本首 token
            ids.extend(x.tolist())
            labels.extend(y)
            pos.extend(range(len(x)))
            seg.extend([seg_id] * len(x))
        n, pad = len(ids), self.max_len - len(ids)
        input_ids = torch.tensor(ids + [self.pad_id] * pad).unsqueeze(0)
        labels = torch.tensor(labels + [IGNORE] * pad).unsqueeze(0)
        position_ids = torch.tensor(pos + [0] * pad).unsqueeze(0)
        seg = torch.tensor(seg + [-1] * pad).unsqueeze(0)
        block = seg.unsqueeze(2).eq(seg.unsqueeze(1))
        causal = torch.tril(torch.ones(self.max_len, self.max_len, dtype=torch.bool))
        valid_key = input_ids.ne(self.pad_id).unsqueeze(1)
        attention_mask = block & causal & valid_key
        return {"input_ids": input_ids, "labels": labels,
                "position_ids": position_ids, "attention_mask": attention_mask}

def causal_lm_loss(logits, labels):
    # logits: [B, T, V], labels: [B, T]
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE,
    )
```

这里 `attention_mask` 是标准布尔掩码，未考虑 FlashAttention 的 varlen 接口；\(T\) 很大时应改用 `cu_seqlens` 和变长 kernel，避免物化 \(T\times T\) 矩阵。若不需要 Packing，把每个样本单独 padding 即可，但 label 移位、`ignore_index` 和有效 Token 数归一化保持不变。

## 7. 工程顺序与限制

一条可复现的预训练数据流水线通常按“抓取与解析、语言与质量过滤、精确去重、近似去重、基准污染检查、分词、长度控制与 Packing、打乱与采样”组织。顺序会影响结果：先清洗再分词能减少无效 Token；先去重再多轮采样可以降低记忆化；Packing 的随机种子要和数据加载器版本一起记录。预训练数据没有完美配方，任何规则都会改变分布；但训练前用少量代理指标检查重复率、PAD 比例、有效 Token 占比和长度分布，通常比训练中发现问题便宜得多。更多训练系统话题可回到 [LLM Training](/topics/llm-training/) 专题。

## 参考资料

1. Tom B. Brown et al. *Language Models are Few-Shot Learners*. 2020. arXiv:2005.14165. https://arxiv.org/abs/2005.14165
2. Colin Raffel et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. 2020. arXiv:1910.10683. https://arxiv.org/abs/1910.10683
3. Katherine Lee et al. *Deduplicating Training Data Makes Language Models Better*. 2021. arXiv:2107.06499. https://arxiv.org/abs/2107.06499
4. Andrei Z. Broder. *On the Resemblance and Containment of Documents*. 1997. https://doi.org/10.1109/SEQUEN.1997.666900
5. Jure Leskovec, Anand Rajaraman, Jeff Ullman. *Mining of Massive Datasets* (2nd ed.). Cambridge University Press, 2014. http://www.mmds.org/
