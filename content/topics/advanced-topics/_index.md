---
title: "Advanced Topics"
description: "面向当前 LLM 研究热点的专题：Long Context、高效注意力、MoE、知识蒸馏、多模态、RAG、Agent、递归模型与 Test-time Compute。"
summary: "LLM 高级技术：长上下文、MoE、蒸馏、多模态、RAG、Agent 与推理时计算。"
topic: "Advanced Topics"
order: 7
weight: 7
highlights: ["Long Context", "MoE", "RAG / Agent", "Multimodal", "Test-time Compute"]
---

## 专题介绍

当基础 Transformer 与训练/推理流程已经清楚之后，很多进阶技术都在回答同一类问题：如何用有限的参数、显存和计算，处理更长的上下文、更多的模态、更复杂的推理任务，并让模型调用外部工具与知识。

本专题覆盖 Long Context 与 Context Extension、Sliding Window / Sparse / Linear Attention、MoE（Mixture of Experts）、Knowledge Distillation、Multimodal LLM 与 Vision Encoder、RAG / Retrieval / Vector Database、LLM Agent / Tool Calling / Function Calling / Planning / Agent Memory、Recurrent Transformer，以及 Test-time Compute。每个主题都以「动机 → 原理 → 公式/结构 → 真实工作 → 局限」的方式展开。

## 技术知识目录

### 1. 长上下文与高效注意力

- [Long Context：上下文窗口与长度扩展](/posts/advanced-long-context/)：Context Window、Context Extension、位置插值与 NTK/YaRN 等长度外推方法。
- [高效注意力：Sliding Window、Sparse 与 Linear Attention](/posts/advanced-efficient-attention/)：Sliding Window Attention、Sparse Attention、Linear Attention 的复杂度与取舍。

### 2. 稀疏与压缩

- [MoE：Mixture of Experts 稀疏架构](/posts/advanced-moe/)：MoE、路由器、负载均衡、稀疏激活与专家并行。
- [Knowledge Distillation：从教师到学生的知识压缩](/posts/advanced-knowledge-distillation/)：软标签、温度、特征蒸馏与 LLM 蒸馏实践。

### 3. 多模态、检索与智能体

- [Multimodal LLM 与 Vision Encoder](/posts/advanced-multimodal-llm/)：Vision Encoder、视觉语言投影器与多模态训练流程。
- [RAG：检索增强生成、Retrieval 与 Vector Database](/posts/advanced-rag/)：RAG 流程、检索、向量数据库、重排与评估。
- [LLM Agent：Tool Calling、Planning 与 Memory](/posts/advanced-agents/)：Tool Calling、Function Calling、规划方法、Agent Memory 与执行循环。

### 4. 序列建模与推理时计算

- [Recurrent Transformer：从 Transformer-XL 到线性递归模型](/posts/advanced-recurrent-transformers/)：递归机制、Transformer-XL、线性递归与混合架构。
- [Test-time Compute：推理阶段的计算扩展](/posts/advanced-test-time-compute/)：思维链、自洽采样、验证器、搜索与推理时扩展规律。

## 学习建议

这个专题不要求按顺序阅读。建议先完成 Transformer、推理与训练专题，再根据自己的方向选读：关心长文档先看 Long Context 与高效注意力；关心产品应用先看 RAG 与 Agent；关心模型架构先看 MoE 与递归模型。
