---
title: "Deep Learning & Engineering"
description: "撑起 LLM 的底层基础：PyTorch Tensor 与 Autograd、神经网络组件、GPU 架构与 CUDA、显存、FLOPs、内存带宽、吞吐与参数量计算。"
summary: "深度学习与工程基础：PyTorch、自动微分、神经网络、GPU/CUDA、性能建模与参数量计算。"
topic: "Deep Learning & Engineering"
order: 8
weight: 8
highlights: ["PyTorch / Autograd", "GPU / CUDA", "FLOPs / Bandwidth", "参数量计算"]
---

## 专题介绍

很多 LLM 问题最终会落到工程细节：一次前向要多少 FLOPs？一个 7B 模型的权重、梯度和优化器状态占多少显存？为什么矩阵乘法在 GPU 上快、但小 batch 解码慢？PyTorch 的 `backward()` 到底做了什么？

这个专题补齐深度学习与系统层的基础：从 PyTorch Tensor、Autograd 与计算图，到神经网络中的 Linear Layer、激活函数与初始化；从 GPU 架构、CUDA 线程模型与显存层级，到 FLOPs、Memory Bandwidth、算术强度与训练/推理吞吐；最后给出模型参数量与显存占用的具体计算方法。

## 技术知识目录

### 1. PyTorch 与自动微分

- [PyTorch Tensor、Autograd 与计算图](/posts/deep-learning-pytorch-autograd/)：PyTorch Tensor、Autograd、Computational Graph、前向/反向传播与 `no_grad`。

### 2. 神经网络基础组件

- [神经网络、Linear Layer、激活函数与优化器](/posts/deep-learning-neural-network/)：Neural Network、Linear Layer、Activation Function、Initialization、Optimizer 与一个完整训练循环。

### 3. GPU 与 CUDA

- [GPU 架构、CUDA 基础与显存](/posts/deep-learning-gpu-cuda/)：GPU Architecture、CUDA Basics、GPU Memory、Matrix Multiplication 与显存占用构成。

### 4. 性能建模与参数量计算

- [FLOPs、Memory Bandwidth、吞吐与参数量计算](/posts/deep-learning-performance-model/)：FLOPs、Memory Bandwidth、Training Throughput、Inference Throughput、Model Parameter Calculation。

## 学习建议

如果你已经在用 PyTorch 训练模型，可以从「GPU 架构与显存」和「FLOPs 与吞吐」开始；如果对自动微分还不熟，按页面顺序阅读即可。这一专题的内容会反复被训练、推理和架构文章引用。
