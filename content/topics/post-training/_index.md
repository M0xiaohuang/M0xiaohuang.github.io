---
title: "Post-training"
description: "预训练之后如何让模型听懂指令、符合偏好：SFT、Instruction Tuning、Chat Template、Reward Model、RLHF/PPO、DPO、GRPO 与 LoRA/QLoRA。"
summary: "模型后训练与对齐：SFT、RLHF/PPO、DPO、GRPO 与参数高效微调。"
topic: "Post-training"
order: 5
weight: 5
highlights: ["SFT", "RLHF / PPO", "DPO", "GRPO", "LoRA / QLoRA"]
---

## 专题介绍

预训练让模型学会了预测下一个 Token，但一个会续写网页的模型并不自动等于一个能听从指令、遵循对话格式、符合人类偏好的助手。后训练（Post-training）就是在预训练模型基础上，用有监督数据、偏好数据和强化学习目标继续调整模型。

本专题先区分 Pretraining 与 Post-training 的目标，再讲清 SFT、Instruction Tuning、Chat Template 与 Conversation Formatting；然后进入偏好学习：Preference Data、Reward Model、RLHF 与 PPO，以及更直接的 DPO 和 GRPO；最后介绍 LoRA、QLoRA 等参数高效微调方法，并串起 Alignment 的整体图景。

## 技术知识目录

### 1. 有监督后训练与对齐概览

- [后训练与 SFT：指令微调、Chat Template 与对齐概览](/posts/post-training-sft-instruction-chat/)：Pretraining 与 Post-training 的区别、Supervised Fine-Tuning、Instruction Tuning、Chat Template、Conversation Formatting、Alignment。

### 2. 偏好学习与强化学习

- [Preference Data、Reward Model 与 RLHF/PPO](/posts/post-training-rlhf-ppo/)：Preference Data、Reward Model、RLHF、PPO、KL 正则与训练流程。
- [DPO：直接偏好优化](/posts/post-training-dpo/)：从 KL 正则化的 RL 目标推导 DPO 损失、隐式奖励与实现要点。
- [GRPO：组相对策略优化](/posts/post-training-grpo/)：组采样、相对优势估计、无 Critic 的 PPO 变体与 DeepSeekMath/DeepSeek-R1。

### 3. 参数高效微调

- [LoRA、QLoRA 与参数高效微调](/posts/post-training-lora-peft/)：Parameter-Efficient Fine-Tuning、LoRA 的低秩分解、QLoRA 的 NF4 与双重量化。

## 学习建议

先读「后训练与 SFT」建立整体流程和对话格式概念，再读「RLHF/PPO」理解偏好学习的基本框架；读完 DPO 与 GRPO 后对比三者差异，最后根据实际微调需求阅读 LoRA/QLoRA。
