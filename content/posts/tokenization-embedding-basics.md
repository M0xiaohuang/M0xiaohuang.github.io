---
title: "Tokenizer 基础：字符、词与子词分词"
date: 2026-12-26T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从编码与解码出发，比较字符、词和子词三种分词粒度，并解释词表、特殊 token 与 token ID 的工程含义。"
summary: "Tokenizer 是文本进入语言模型前的第一道接口。本文梳理字符、词与子词分词的取舍，说明词表、特殊 token 和 token ID 的作用与常见陷阱，并给出最小 Python 示例。"
categories: ["Tokenization & Embedding"]
tags: ["Tokenizer", "子词分词", "词表", "特殊 Token"]
series: ["Tokenizer 与表示"]
weight: 10
ShowToc: true
math: true
---

> 模型看到的不是文字，而是一串整数。Tokenizer 决定了这串整数有多长、词表有多大，以及哪些信息会在切分时丢失。

## 1. Tokenizer 做什么：编码与解码

Tokenizer 是字符串与离散符号序列之间的双向接口。编码把原始文本 \(s\) 映射为 token ID 序列 \(\mathbf{t}=(t_1,\dots,t_n)\)，其中每个 \(t_i\) 都是词表下标；解码则把 ID 序列还原成字符串。理想情况下两者互逆，但实际系统往往只能做到“近无损”：

\[
\operatorname{encode}(s)=[t_1,\dots,t_n], \qquad t_i\in\{0,\dots,V-1\}.
\]

归一化会改写原始形式，例如 Unicode 规范化、大小写折叠、连续空白压缩；词级分词把未登录词折叠成 `<unk>`，解码后无法恢复原词；字节级方案则可能需要先拼接字节再按 UTF-8 解码。因此更准确的理解是：Tokenizer 定义了一套文本到 ID 的确定性规则，训练和推理必须使用同一套规则。即使同属一个模型系列，不同版本也可能更换词表；直接替换 tokenizer 会让 ID 与嵌入矩阵的行错位。

分词粒度的选择是第一个工程决策：字符、词，还是子词。三者的差异集中在词表大小 \(V\)、序列长度、未登录词（OOV）处理、形态变化与多语言覆盖，以及单个 token 的语义密度。

## 2. 字符分词：最小词表与最长序列

字符分词把每个 Unicode 字符当作一个 token。英文 `cat` 变成 3 个 token，中文“猫”在按 code point 切分时通常是一个 token。它有三个明显优点：词表很小，通常只需要几千个字符；只要字符集覆盖输入，就不会出现词级 OOV；拼写错误、词形变化和混合语言都能由字符序列自然表达。

代价同样明显。序列会变长，注意力计算和位置编码都要为更多位置买单；单个字符的语义密度低，模型必须自己组合出词、词缀和句法；如果按 UTF-8 字节而不是 Unicode 字符切分，一个常用汉字通常占 3 个字节，长度还会继续膨胀。此外，Unicode code point 并不总等于用户感知的“一个字符”，组合附加符号和 ZWJ emoji 由多个 code point 组成，按 code point 计数也可能把一个可见字符切开。纯字符级方案常见于早期字符语言模型，现代大模型更多把它作为子词词表的初始符号或兜底手段。

## 3. 词分词：语义密度与 OOV 难题

词分词先按空白和标点切词，再为每个词分配 ID。每个 token 接近一个完整语义单位，序列短，模型更容易直接学习词级搭配，对以空格分词的英语尤其自然。问题在于，词表会随语料、领域和形态变化迅速膨胀：`run`、`running`、`ran` 被当成互不相关的 ID，参数利用率低；专有名词、拼写错误、新词和低资源语言很容易落入 `<unk>`，而 UNK 把不同的词压成同一个符号，解码时无法区分。中文、日文、泰文等又没有统一空格边界，需要外部词典或额外切分器，切分错误会一路传到下游。

词分词并非一无是处：在词表受控的领域、检索键构造或传统文本分析中，它仍然直接有效；但对于开放域的神经网络语言模型，词表大小和 OOV 很难同时兼顾。

## 4. 子词分词：在词表与序列长度之间折中

子词分词从较小的基础单元出发，用统计方法学习高频片段：常见词可以保持为一个或少数几个 token，罕见词则拆成更小的子词或字符。它同时控制词表规模与序列长度，是现代大模型的标准选择。BPE、WordPiece 和 Unigram 是三类代表算法，分别与 GPT 系列、BERT、T5 等模型关系密切，具体训练与编码规则见 [BPE、WordPiece 与 Unigram](/posts/tokenization-embedding-bpe-wordpiece-unigram/)。

字节级 BPE 把基础单元进一步降到字节，任何 UTF-8 文本都能编码，基本消除了 UNK，一个多字节字符可能横跨多个 token，解码时要先拼字节流再按 UTF-8 还原，细节见 [BBPE 分词器详解](/posts/bbpe-tokenizer/)。子词方案的代价是切分边界不必符合语言学词界，同一字符串可能有多种切分；token 数与字符数不再一一对应，上下文预算、截断位置和计费都必须以 token 为单位。

| 粒度 | 词表大小 | 序列长度 | OOV 风险 | 多语言与形态 | 语义密度 |
| --- | --- | --- | --- | --- | --- |
| 字符 | 很小 | 很长 | 低，取决于字符覆盖 | 好，但不区分词语 | 低 |
| 词 | 很大 | 短 | 高，依赖 UNK | 形态丰富语言和中文较差 | 高 |
| 子词/字节 | 中等 | 中等 | 低或无 | 较好，共享高频片段 | 中高 |

## 5. 词表、特殊 token 与 token ID

### 5.1 词表和 ID 只是标签

词表是 token 字符串到整数 ID 的双向映射。ID 是任意分配的索引，数值大小和相邻关系没有语义：ID 5 与 ID 6 对应的嵌入向量不会因此更相似，几何关系完全由训练学出来。词表大小 \(V\) 会直接进入参数预算：隐藏维度为 \(d\) 时，输入嵌入和独立输出投影合计约 \(2Vd\) 个参数，共享权重时约 \(Vd\)，具体推导见 [Token Embedding、Embedding 矩阵与 Weight Tying](/posts/tokenization-embedding-token-embeddings/)。

为了让特殊符号不被分词算法拆开，通常要把它们单独加入词表并预留独立 ID。普通文本中的字面字符串也要避免意外命中特殊 token；在训练语料中出现 `<eos>` 文本时，是过滤、转义还是当作普通内容，必须与推理时的模板保持一致。

### 5.2 特殊 token 的作用与风险

- `<pad>`：批处理中把序列补齐到同一长度。它不携带内容，必须配合 attention mask 和 loss mask；否则模型会关注 padding，或者把 padding 当作预测目标，使损失被稀释。并非所有模型都必须有 PAD token，长度固定或样本打包（packing）的方案可以不用它。
- `<bos>`：序列起始标记，为自回归生成提供明确的初始条件，也可在分类任务中充当句首表示。是否添加、加在哪些输入上取决于模型设计，不能无条件套用。
- `<eos>`：序列结束标记。训练样本缺少 EOS 时，模型不知道何时停止；多轮对话中它还可能承担话轮边界。生成时遇到 EOS 通常表示正常终止，但需要区分 EOS 与长度上限、停止词。
- `<unk>`：词表外兜底。它会丢失词形信息并混淆梯度；字节级或覆盖充分的子词方案通常尽量少用甚至不用 UNK。
- 控制 token：聊天模板中的角色标记、工具调用标记、`<|endoftext|>` 等属于结构化控制符，不是普通文本。它们应被加入特殊 token 列表，避免被合并规则拆开，并由模板层注入而不是让用户自由拼接。

特殊 token 也是常见的故障源。用户输入若原样包含 `<eos>` 或角色控制串，而系统没有过滤或转义，就可能伪造边界、提前终止或绕过聊天模板。另一个高频错误是数据处理和推理流程都调用 `add_special_tokens=True`，导致 BOS/EOS 重复插入；或者训练时把 PAD 计入损失，推理时却依赖不同的 mask。工程上应固定 tokenizer 版本、显式声明特殊 token 的 ID 与添加策略，并让训练和推理共享同一套模板。

## 6. 一个最小 Python 示例

下面的字符级 tokenizer 先放入特殊 token，再按排序后的字符建立词表，编码时加上 BOS/EOS，解码时跳过它们并保留 UNK 作为可观测标记：

```python
text = "low lower lowest"
specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
chars = sorted(set(text))
vocab = {tok: i for i, tok in enumerate(specials + chars)}
inv_vocab = {i: tok for tok, i in vocab.items()}

def encode(s):
    return (
        [vocab["<bos>"]]
        + [vocab.get(ch, vocab["<unk>"]) for ch in s]
        + [vocab["<eos>"]]
    )

def decode(ids):
    skip = {vocab["<bos>"], vocab["<eos>"], vocab["<pad>"]}
    return "".join(inv_vocab[i] for i in ids if i not in skip)

ids = encode("low lower")
print(vocab["<bos>"], ids)
print(decode(ids))   # "low lower"
```

这段代码刻意暴露了两个事实：ID 顺序由插入顺序决定，换一种排序就会得到不同整数；遇到词表外字符时，字符级方案可以保留为字符，词级方案却只能输出 UNK。真正的子词 tokenizer 在这套骨架上增加了训练得到的合并规则或概率切分表。

## 7. 真实模型中的选择

现代语言模型几乎都采用子词或字节级方案。GPT-2 使用 byte-level BPE，把字节映射为可见 Unicode 字符后做 BPE；OpenAI 的 tiktoken 实现了 `cl100k_base`、`o200k_base` 等字节级 BPE 词表，用于较新的 GPT 模型。BERT 使用约 3 万词的 WordPiece 词表，以 `##` 表示词内续接片段，并配有 `[CLS]`、`[SEP]`、`[PAD]`、`[UNK]`、`[MASK]` 等特殊 token。T5 使用 SentencePiece，以 `▁` 表示空格并在原始字符序列上学习子词。Llama 2 使用 SentencePiece 系 BPE，Llama 3 则转向基于 tiktoken 的 128K 词表 BPE。不同模型对同一段文本的 token 数和切分边界可能差别很大，这正是 tokenizer 与模型必须配套使用的原因。

### 参考资料

1. Sennrich, Haddow, Birch. *Neural Machine Translation of Rare Words with Subword Units*. ACL 2016. arXiv:1508.07909. https://arxiv.org/abs/1508.07909
2. Kudo. *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates*. ACL 2018. arXiv:1804.10959. https://arxiv.org/abs/1804.10959
3. Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019. arXiv:1810.04805. https://arxiv.org/abs/1810.04805
4. Radford et al. *Language Models are Unsupervised Multitask Learners*. 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
5. OpenAI. *tiktoken* (official repository). https://github.com/openai/tiktoken
6. Meta AI (Llama Team). *The Llama 3 Herd of Models*. 2024. arXiv:2407.21783. https://arxiv.org/abs/2407.21783
