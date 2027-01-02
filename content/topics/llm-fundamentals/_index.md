---
title: "LLM Fundamentals"
description: "从语言模型的基本定义出发，建立 Next Token Prediction、概率建模、Softmax、交叉熵、梯度下降、反向传播与张量运算的完整基础。"
summary: "LLM 基础知识：语言模型、自回归、Softmax、交叉熵、反向传播与张量运算。"
topic: "LLM Fundamentals"
order: 1
weight: 1
highlights: ["语言模型", "Softmax", "反向传播", "张量运算"]
---

## 专题介绍

大语言模型看起来庞大而复杂，但它做的事情可以用一句话概括：**根据已有上下文，预测下一个 Token 的概率分布**。这个目标背后是自回归分解、条件概率链式法则、Softmax 归一化、交叉熵损失，以及通过梯度下降和反向传播不断调整参数。

本专题先不急着谈 Transformer，而是把「语言模型如何变成可训练的数学对象」这条线讲清楚。掌握这些内容之后，再阅读 Tokenization、Transformer 架构与训练专题会轻松很多。

## 技术知识目录

### 1. 语言模型与自回归分解

- [从 y=kx+b 到 LLM](/posts/linear2llm/)：用一个线性函数串起神经元、MLP、Attention 与 LLM 的整体直觉。
- [语言模型与下一 Token 预测](/posts/llm-fundamentals-language-models/)：NLP 与 Language Model、什么是 Large Language Model、Next Token Prediction、自回归语言模型、条件概率与联合概率、Token 序列概率计算。

### 2. 输出归一化与训练目标

- [Softmax 与交叉熵](/posts/llm-fundamentals-softmax-cross-entropy/)：Softmax 的数值稳定实现、Cross Entropy、最大似然与困惑度（Perplexity）。

### 3. 参数如何被优化

- [梯度下降与反向传播](/posts/llm-fundamentals-gradient-descent-backprop/)：Gradient Descent、Backpropagation、计算图、链式法则与一个小型网络的完整推导。

### 4. 张量与矩阵运算

- [Tensor、矩阵乘法与张量运算](/posts/llm-fundamentals-tensor-matmul/)：Tensor 基础、矩阵乘法与张量运算、广播、einsum，以及 Transformer 中的维度变化。

## 学习建议

1. 先读「语言模型与下一 Token 预测」，理解联合概率如何分解为条件概率的乘积。
2. 接着读「Softmax 与交叉熵」，把模型输出、损失函数和最大似然估计连起来。
3. 然后用「梯度下降与反向传播」理解参数如何更新，最后用「Tensor、矩阵乘法与张量运算」把这些公式落到实际张量形状上。
