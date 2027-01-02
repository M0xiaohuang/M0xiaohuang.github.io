---
title: "Tokenization & Embedding"
description: "文本如何变成整数，整数又如何变成向量：Tokenizer、子词算法、BBPE、词表、特殊 Token、Embedding 矩阵与 Weight Tying。"
summary: "文本表示：从 Tokenizer、BPE/BBPE/WordPiece/Unigram 到 Token Embedding 与 Weight Tying。"
topic: "Tokenization & Embedding"
order: 2
weight: 2
highlights: ["Tokenizer", "BPE / BBPE", "SentencePiece", "Embedding"]
---

## 专题介绍

神经网络不能直接读取字符串。Tokenizer 负责把文本切成 Token 并映射为整数 ID，Embedding 层再把每个 ID 查表成一个可学习的向量。这一步决定了模型能看到怎样的文本、序列有多长、词表有多大，也影响多语言、代码、Emoji 与罕见字符的表示方式。

本专题从分词的基本取舍出发，比较 Character / Word / Subword 三类方案，重点讲清 BPE、BBPE、WordPiece、Unigram Language Model 与 SentencePiece 的思想和差异，最后落到 Token Embedding、Embedding 矩阵与 Weight Tying。

## 技术知识目录

### 1. Tokenizer 基础与切分粒度

- [Tokenizer 基础：字符、词与子词分词](/posts/tokenization-embedding-basics/)：Tokenizer 基础、Character Tokenization、Word Tokenization、Subword Tokenization、Vocabulary、Special Tokens、Token IDs。

### 2. 子词分词算法

- [BPE、WordPiece 与 Unigram](/posts/tokenization-embedding-bpe-wordpiece-unigram/)：BPE、WordPiece、Unigram Language Model、SentencePiece 的训练目标与编码方式对比。
- [BBPE 分词器详解：从字节、BPE 合并到 GPT-4 正则](/posts/bbpe-tokenizer/)：Byte-level BPE 的字节底座、合并规则、正则预切分、特殊 Token、保存加载与 `tiktoken` 互操作。

### 3. 从 Token ID 到向量

- [Token Embedding、Embedding 矩阵与 Weight Tying](/posts/tokenization-embedding-token-embeddings/)：Token Embedding、Embedding Matrix、查表与矩阵乘法的等价关系、输出层共享权重（Weight Tying）。

## 学习建议

先读「Tokenizer 基础」建立词表、Token ID 与特殊 Token 的概念，再读「BPE、WordPiece 与 Unigram」理解子词算法，随后进入更完整的 BBPE 实现剖析，最后读 Embedding 文章，把离散 ID 与连续向量空间连接起来。
