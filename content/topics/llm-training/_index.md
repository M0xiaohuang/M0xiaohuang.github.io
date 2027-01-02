---
title: "LLM Training"
description: "模型如何从数据中学习：预训练目标、数据清洗与去重、Packing、Loss Masking、Batch 与梯度累积、AdamW、学习率调度、混合精度、分布式并行与 Scaling Laws。"
summary: "LLM 预训练：数据、目标、优化器、混合精度、分布式并行与 Scaling Laws。"
topic: "LLM Training"
order: 4
weight: 4
highlights: ["Pretraining", "AdamW", "BF16", "分布式并行", "Scaling Laws"]
---

## 专题介绍

预训练是大语言模型获得通用语言能力的阶段。它的目标函数并不复杂——Causal Language Modeling 就是不断预测下一个 Token——但真正把模型训练出来，需要一整套数据、优化与系统工程的配合。

本专题沿着一次真实预训练的流程展开：数据如何清洗、去重、打包成训练样本，标签如何移位与做 Loss Masking；Batch Size、Micro Batch 与梯度累积之间是什么关系；Adam/AdamW、学习率调度、Warmup、Weight Decay 与梯度裁剪如何共同稳定训练；FP32/FP16/BF16 与混合精度如何节省显存；数据并行、张量并行、流水线并行与 ZeRO 如何扩展到大集群；最后用 Scaling Laws 讨论参数量、数据量与计算预算之间的经验规律。

## 技术知识目录

### 1. 预训练目标与数据

- [预训练全流程：Causal LM、数据清洗、去重与 Packing](/posts/llm-training-pretraining-data/)：Pretraining、Causal Language Modeling、Training Dataset、Data Cleaning、Data Deduplication、Data Packing、Training Samples、Label Shift、Loss Masking、Cross Entropy Loss。

### 2. Batch 与梯度累积

- [Batch Size、Micro Batch 与梯度累积](/posts/llm-training-batch-accumulation/)：Batch Size、Micro Batch Size、Gradient Accumulation 与显存/吞吐权衡。

### 3. 优化器与训练稳定性

- [Adam、AdamW、学习率调度与梯度裁剪](/posts/llm-training-optimizers-schedule/)：Adam、AdamW、Learning Rate、Learning Rate Scheduler、Warmup、Weight Decay、Gradient Clipping。

### 4. 精度与显存

- [FP32、FP16、BF16 与混合精度训练](/posts/llm-training-mixed-precision/)：FP32 / FP16 / BF16、Mixed Precision Training、Loss Scaling、Checkpoint。

### 5. 分布式训练

- [分布式训练：数据、张量、流水线与 ZeRO 并行](/posts/llm-training-distributed-parallel/)：Distributed Training、Data Parallelism、Tensor Parallelism、Pipeline Parallelism、ZeRO/FSDP。

### 6. Scaling Laws

- [Scaling Laws：从 Kaplan 到 Chinchilla](/posts/llm-training-scaling-laws/)：参数量、数据量、计算量与损失之间的经验缩放规律，以及 Chinchilla 的 compute-optimal 结论。

## 学习建议

如果只关心概念，先读「预训练全流程」与「Scaling Laws」；如果要理解实际训练配置，按顺序读完全部文章，尤其注意优化器、混合精度和分布式并行之间的相互约束。
