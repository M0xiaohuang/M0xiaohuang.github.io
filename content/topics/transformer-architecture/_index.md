---
title: "Transformer Architecture"
description: "从整体架构到每个组件：Encoder/Decoder、位置编码、RoPE、Self-Attention、Causal Mask、多头注意力、MQA/GQA、SwiGLU、归一化、残差与 Logits。"
summary: "Transformer 核心架构：注意力、位置编码、FFN、归一化、残差与输出层。"
topic: "Transformer Architecture"
order: 3
weight: 3
highlights: ["Self-Attention", "RoPE", "GQA", "SwiGLU", "RMSNorm"]
---

## 专题介绍

Transformer 是当代大语言模型的核心架构。它用 Self-Attention 在序列内部建立动态的信息交互，用逐位置前馈网络做特征变换，再通过残差连接和归一化把很多层稳定地堆叠起来。

本专题按照数据流顺序拆解一个 Decoder-only Transformer：输入如何加入位置信息，Attention 如何计算 Q/K/V 与因果权重，MQA/GQA 如何减少 KV Cache，FFN/SwiGLU 如何工作，LayerNorm/RMSNorm 与 Pre-Norm 如何影响训练稳定性，以及最后的 Logits 与 Language Modeling Head 如何产生词表概率。

## 技术知识目录

### 1. 整体结构与位置信息

- [Transformer 整体架构：Encoder、Decoder 与 Decoder-only](/posts/transformer-overall-architecture/)：Transformer 整体架构、Encoder、Decoder、Encoder-Decoder、Decoder-only、GPT Architecture。
- [位置编码与 RoPE](/posts/transformer-positional-encoding-rope/)：Positional Encoding、Sinusoidal Position Embedding、RoPE 的推导与实现。

### 2. 注意力机制

- [Self-Attention：Q、K、V、缩放点积与因果掩码](/posts/transformer-self-attention/)：Self-Attention、Query / Key / Value、Scaled Dot-Product Attention、Causal Attention、Causal Mask、Multi-Head Attention。
- [MQA 与 GQA](/posts/transformer-mqa-gqa/)：Multi-Query Attention、Grouped Query Attention、KV Cache 与注意力头共享。

### 3. 前馈网络、归一化与残差

- [Feed Forward Network、GeLU 与 SwiGLU](/posts/transformer-feed-forward-swiglu/)：Feed Forward Network、GeLU、SwiGLU 与中间维度计算。
- [残差连接、LayerNorm、RMSNorm 与 Transformer Block](/posts/transformer-residual-norm-block/)：Residual Connection、LayerNorm、RMSNorm、Pre-Norm / Post-Norm、Transformer Block。

### 4. 输出层

- [Logits 与 Language Modeling Head](/posts/transformer-logits-lm-head/)：Logits、Language Modeling Head、词表投影与输出概率。

## 学习建议

阅读顺序建议按照页面下方的文章顺序进行：先建立整体数据流和位置编码的直觉，再深入 Attention，随后补齐 MQA/GQA、FFN、归一化与残差这些工程上非常关键的组件，最后看输出层如何把隐藏状态变成下一个 Token 的概率。
