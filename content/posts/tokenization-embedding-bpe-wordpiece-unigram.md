---
title: "BPE、WordPiece 与 Unigram：三类子词分词算法"
date: 2026-12-26T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从合并规则、似然目标到概率裁剪，系统比较 BPE、WordPiece 与 Unigram 三类子词分词算法，并说明 SentencePiece 的工程实现。"
summary: "子词分词如何在词表大小与序列长度之间取平衡？本文对比 BPE、WordPiece 和 Unigram 的训练目标与编码方式，解释 SentencePiece 的 ▁ 符号、可逆解码及真实模型中的选择。"
categories: ["Tokenization & Embedding"]
tags: ["Tokenizer", "BPE", "WordPiece", "Unigram", "SentencePiece"]
series: ["Tokenizer 与表示"]
weight: 20
ShowToc: true
math: true
---

> 子词分词的核心不是把词切短，而是用有限的词表解释尽可能多的文本。三类主流算法给出了三种不同的“解释标准”。

## 1. 同一个问题，三条技术路线

字符分词词表小但序列长，词分词序列短却要面对巨大的词表和未登录词（OOV）；子词分词试图取中间路线：词表控制在数万量级，常见词保持完整，罕见词拆成可复用的片段。BPE、WordPiece 与 Unigram 都服务于这个目标，但出发点和优化准则不同：前两者从少量基础符号出发不断合并，Unigram 则从大候选词表出发逐步裁剪；编码时，BPE 依赖合并顺序，WordPiece 常用最长匹配，Unigram 用动态规划求最大概率切分。

理解这些差异比记住“哪个模型用了哪个算法”更重要。词表大小、训练语料、归一化与预切分规则都会影响实际效果；算法本身只是生成词表与切分规则的方式。

## 2. BPE：频率驱动的贪心合并

Byte Pair Encoding 源自数据压缩，Sennrich 等人将其引入神经机器翻译。标准训练流程是：把语料预切分为词（或直接处理字节），每个词表示为符号序列并附带词频 \(f(w)\)；初始词表是所有基础符号；每一步统计所有相邻符号对的加权出现次数：

\[
\operatorname{score}_{\text{BPE}}(a,b)=\sum_{w} f(w)\,c_{ab}(w),
\]

其中 \(c_{ab}(w)\) 是符号对 \((a,b)\) 在词 \(w\) 当前切分中相邻出现的次数。选择得分最高的对 \((a,b)\)，把合并后的符号 \(ab\) 加入词表，并在语料中执行这次合并，重复直到达到目标词表大小。最终得到的是一张有序的合并表，顺序就是每个新符号的“排名”。

一个具体例子是语料中 `low` 出现 5 次、`lower` 2 次、`lowest` 1 次。最初 `(l,o)` 出现 8 次，合并成 `lo`；此时 `(lo,w)` 仍出现 8 次，再合并成 `low`。之后 `lower` 变为 `low e r`，`lowest` 变为 `low e s t`。如果加入词尾标记，合并结果会有所不同，但“按频率从高到低合并”的机制不变。

BPE 的编码并不是重新做频率统计，而是按学到的合并顺序依次执行：先把文本拆成基础符号，再让每个 merge 从左到右合并相邻匹配。下面的简化实现省略了词频加权和预切分，只保留核心机制：

```python
from collections import Counter

def train_bpe(words, num_merges):
    words = [list(w) for w in words]
    merges = []
    for _ in range(num_merges):
        pairs = Counter(
            (w[i], w[i + 1]) for w in words for i in range(len(w) - 1)
        )
        if not pairs:
            break
        (a, b), _ = pairs.most_common(1)[0]
        merged = a + b
        merges.append((a, b))
        for w in words:
            i = 0
            while i < len(w) - 1:
                if w[i] == a and w[i + 1] == b:
                    w[i:i + 2] = [merged]
                else:
                    i += 1
    return merges

def encode_bpe(word, merges):
    symbols = list(word)
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols[i:i + 2] = [a + b]
            else:
                i += 1
    return symbols

merges = train_bpe(["low", "low", "lower", "lowest"], num_merges=6)
print(merges)
print(encode_bpe("lowest", merges))
```

BPE 的优点是简单、训练快、编码确定且压缩率高；字节级 BPE 还能让任意字节串都有表示。缺点也来自贪心：每一步只看当前最高频的 pair，早期合并无法撤销，容易把高频但未必有意义的片段固化进词表；合并次数和预切分规则会显著改变结果，而且训练目标不直接对应下游语言模型损失。实际系统常先做正则预切分，再在每个片段内执行 BPE，避免跨词或跨标点产生奇怪的合并。

## 3. WordPiece：用似然与 PMI 挑选合并

WordPiece 由 Schuster 与 Nakajima 提出，之后因 BERT 而广为人知。它同样从基础符号开始、逐步合并，但选择候选对的准则不是绝对频次，而是类似点互信息（PMI）的关联度：

\[
s(a,b)=\frac{\operatorname{count}(ab)}{\operatorname{count}(a)\,\operatorname{count}(b)}.
\]

忽略与候选对无关的常数，最大化这个比值与最大化 \(\log\frac{P(a,b)}{P(a)P(b)}\) 等价。直观地说，BPE 会偏好“组成部分本来就很常见”的对，WordPiece 则偏好“共同出现次数远超各自独立出现预期”的对。例如，一对符号各出现 1000 次、共同出现 100 次，得分约为 \(10^{-4}\)；另一对各出现 10 次、共同出现 5 次，得分约为 \(0.05\)。后者的原始频次低得多，却因关联更强而被优先考虑。WordPiece 可理解为每一步选择能最大程度提升语料似然的合并，只是用贪心近似求解。

WordPiece 与 BPE 的另一个关键差异在编码阶段。BERT 的 WordPiece 实现采用从左到右的最长匹配：在当前词的开头寻找词表中最长的可匹配子串作为第一个 token，后续子串加上 `##` 前缀表示词内续接；如果某个位置连单个字符都无法匹配，整个词会退化为 `[UNK]`。例如 `playing` 可能切成 `play` 与 `##ing`，解码时去掉 `##` 再拼接即可。注意“训练时按合并评分、推理时按最长匹配”并不是同一个优化过程，这是 WordPiece 实现中常被忽略的一点。BERT 使用约 3 万词的 WordPiece 词表；它仍以 Unicode 字符为基础，不是字节级方案，字符覆盖不足时会出现 UNK。

## 4. Unigram：先大词表，再按概率裁剪

Unigram 语言模型分词由 Kudo 提出，思路与 BPE、WordPiece 相反：先构造一个较大的候选词表（通常包含字符和语料中的高频子串），再通过概率建模和裁剪逐步缩小。它假设一个切分 \(\mathbf{x}=(x_1,\dots,x_M)\) 的概率是各子词概率的乘积：

\[
P(\mathbf{x})=\prod_{i=1}^{M}p(x_i), \qquad \sum_{x\in V}p(x)=1.
\]

一个字符串 \(X\) 可以有多种切分方式，训练目标是在所有切分上边缘化后的对数似然：

\[
\mathcal{L}(X)=\log\sum_{\mathbf{x}\in S(X)}\prod_{i=1}^{|\mathbf{x}|}p(x_i).
\]

给定当前词表，最优切分可由 Viterbi 动态规划求得：

\[
\mathbf{x}^{*}=\arg\max_{\mathbf{x}\in S(X)}\sum_{i=1}^{|\mathbf{x}|}\log p(x_i).
\]

训练用 EM 算法最大化语料总似然：E 步在切分格上计算后验概率 \(P(\mathbf{x}\mid X)\) 以及每个子词的期望出现次数；M 步重新归一化这些期望计数来更新 \(p(x)\)。EM 收敛后，逐个计算“把某个 token 从词表删掉会让语料总对数似然下降多少（即损失增加多少）”，裁剪掉下降量最小的一批 token，再重新跑 EM 和裁剪，直到达到目标词表大小。这种“删除影响最小者”的策略会偏向保留能覆盖大量文本、且不易被其他切分替代的片段。

Unigram 的编码在给定词表上用 Viterbi 找到最大概率切分；如果长度上限为 \(L\)，朴素动态规划可在 \(O(nL)\) 内完成。它天然支持**多种切分**：训练时可以按后验概率采样切分作为数据增强，即 subword regularization，以提升模型对切分歧义的鲁棒性；推理时通常取最优切分。这里的 “Unigram” 指切分模型中各子词概率独立，不是说整个语言模型是 unigram。Unigram 的优点是目标明确、词表经过全局裁剪、支持概率采样；代价是 EM 与裁剪更复杂，训练和推理的常数开销通常高于 BPE。

## 5. SentencePiece：把空白也纳入建模

SentencePiece 是 Kudo 与 Richardson 发布的语言无关分词工具，支持 Unigram 和 BPE 两种模型类型。传统流程往往依赖语言特定的预切分器，比如英语按空格、中文需要额外词典或字符规则；SentencePiece 则把原始文本先做 Unicode 归一化，然后直接视为字符序列，通过 meta symbol `▁`（U+2581）显式表示空格。例如 `"Hello world"` 默认会表示成类似 `▁Hello▁world` 的字符序列（句首还会补虚拟前缀空格），之后的学习、合并或裁剪都在这个序列上进行。解码时把 piece 拼接，再把 `▁` 还原为空格，并按配置处理句首虚拟空格。

这样做的好处是空格成为模型可见的普通符号，不需要“词”的定义，中文、日文、泰文和英语可以共享同一套流程；同时因为切分结果仍保留空白信息，解码在设计上是可逆的。不过要注意，默认的 Unicode 归一化（如 NFKC）可能改变原始字符，特殊 token 或字节回退也可能影响严格还原，因此 `decode(encode(s))` 不一定逐字节等于原文。若字符覆盖不足，未登录字符仍会出现 UNK；开启 `byte_fallback` 后，未知字符可以拆成 UTF-8 字节 token（如 `<0xE4>`），进一步减少 UNK，但词表会多一些字节符号。

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="spm",
    vocab_size=32000,
    model_type="unigram",      # 也可设为 "bpe"
    character_coverage=0.9995,
    byte_fallback=True,
)

sp = spm.SentencePieceProcessor(model_file="spm.model")
ids = sp.encode("Hello 世界", out_type=int)
print(sp.encode("Hello 世界", out_type=str))
print(ids)
print(sp.decode(ids))
```

训练数据中的空格会被 `▁` 保留，模型只保存 `spm.model` 与 `.vocab` 即可复现分词过程，因此 SentencePiece 很适合需要自包含分词器的跨语言项目。

## 6. 三类算法对比

| 维度 | BPE | WordPiece | Unigram |
| --- | --- | --- | --- |
| 起点与方向 | 字符/字节，从小词表逐步合并 | 字符，从小词表逐步合并 | 大候选词表，逐步裁剪 |
| 选择准则 | 相邻 pair 的加权频次最高 | 似然提升最大，PMI 风格评分 | EM 估概率，删去损失增加最小的 token |
| 目标函数 | 频率/压缩式贪心，无显式概率模型 | 似然驱动，单步贪心近似 | 边缘似然 \(\log\sum_{\mathbf{x}}\prod_i p(x_i)\) |
| 编码方式 | 按 merge 排名依次合并 | BERT 实现用最长匹配，`##` 标续接 | Viterbi 最大概率切分 |
| 多切分与正则化 | 默认单一结果 | 默认单一结果 | 可按后验采样切分 |
| 典型模型 | GPT 系列（byte-level BPE） | BERT、DistilBERT 等 | T5 等使用 SentencePiece 的模型 |

三类算法没有绝对赢家。BPE 胜在简单、稳定、生态成熟；WordPiece 的关联度评分更适合构建类似 BERT 的掩码语言模型词表；Unigram 的概率框架便于做子词正则化和系统性词表裁剪。评估时除了看词表大小，还应检查目标语言上的切分 fertility（每词或每句平均 token 数）、UNK 率、压缩率，以及下游任务表现。

## 7. 真实模型中的使用

GPT 系列是 BPE/字节级 BPE 的代表：GPT-2 使用 byte-level BPE，较新的 OpenAI 模型通过 tiktoken 使用 `cl100k_base`、`o200k_base` 等字节级词表。BERT 使用 WordPiece，约 3 万词表，并带有 `[CLS]`、`[SEP]`、`[PAD]`、`[UNK]`、`[MASK]` 等特殊 token。T5 使用 SentencePiece，公开的 `spiece.model` 属于 Unigram 类型，词表规模为 32,000；ALBERT 和 XLNet 的公开实现也采用 SentencePiece。需要强调，SentencePiece 是工具而不是单一算法，它同时支持 Unigram 与 BPE；某个模型具体用哪种模型类型、是否开启 byte fallback，应以发布的分词器配置为准，不能只凭“用了 SentencePiece”下结论。

替换分词器也不是免费的：词表改变后，嵌入矩阵和输出层尺寸随之改变，通常需要重新初始化这些参数并继续预训练，否则原有 token 的语义对应关系会被破坏。因此复现或微调模型时，务必同时锁定 tokenizer、词表和特殊 token 配置。

### 参考资料

1. Sennrich, Haddow, Birch. *Neural Machine Translation of Rare Words with Subword Units*. ACL 2016. arXiv:1508.07909. https://arxiv.org/abs/1508.07909
2. Schuster, Nakajima. *Japanese and Korean Voice Search*. ICASSP 2012. https://doi.org/10.1109/ICASSP.2012.6289079
3. Kudo. *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates*. ACL 2018. arXiv:1804.10959. https://arxiv.org/abs/1804.10959
4. Kudo, Richardson. *SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing*. EMNLP 2018 System Demonstrations. arXiv:1808.06226. https://arxiv.org/abs/1808.06226
5. Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019. arXiv:1810.04805. https://arxiv.org/abs/1810.04805
6. Radford et al. *Language Models are Unsupervised Multitask Learners*. 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
