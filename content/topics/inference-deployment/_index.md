---
title: "Inference & Deployment"
description: "模型生成与部署的系统视角：Prefill/Decode、KV Cache、采样策略、量化、FlashAttention、PagedAttention、Continuous Batching、vLLM、ONNX 与端侧推理。"
summary: "推理与部署：KV Cache、采样、量化、注意力加速、服务化与端侧推理。"
topic: "Inference & Deployment"
order: 6
weight: 6
highlights: ["KV Cache", "Sampling", "量化", "vLLM", "端侧推理"]
---

## 专题介绍

大模型训练是一次性的高成本投入，推理则要在服务生命周期内持续发生。推理的瓶颈通常不只是 FLOPs：KV Cache 的显存占用、内存带宽、批处理调度、注意力实现与数值精度都会显著影响吞吐和延迟。

本专题从自回归生成与 Prefill/Decode 两个阶段讲起，推导 KV Cache 的显存公式；然后介绍 Greedy、Temperature、Top-k/Top-p、Repetition Penalty 与 Beam Search 等解码策略；接着讨论 INT8/INT4、GPTQ、AWQ 与 GGUF 量化；再深入 FlashAttention、PagedAttention、Continuous Batching 与 vLLM 这些核心推理系统技术；最后讨论 ONNX、Model Serving 以及 CPU/GPU/NPU 和 Android 本地推理。

## 技术知识目录

### 1. 生成过程与 KV Cache

- [自回归生成、Prefill/Decode 与 KV Cache](/posts/inference-autoregressive-kv-cache/)：Autoregressive Generation、Prefill、Decode、KV Cache、KV Cache Memory。

### 2. 解码与采样

- [采样策略：Greedy、Temperature、Top-k、Top-p 与 Beam Search](/posts/inference-sampling-decoding/)：Sampling、Greedy Decoding、Temperature、Top-k Sampling、Top-p Sampling、Repetition Penalty、Beam Search。

### 3. 量化

- [模型量化：INT8、INT4、GPTQ、AWQ 与 GGUF](/posts/inference-quantization/)：Quantization、INT8、INT4、GPTQ、AWQ、GGUF 的原理、工具链与取舍。

### 4. 注意力与推理系统加速

- [FlashAttention](/posts/inference-flashattention/)：IO-aware 精确注意力、tiling 与 online softmax。
- [PagedAttention、Continuous Batching 与 vLLM](/posts/inference-pagedattention-vllm/)：PagedAttention、Continuous Batching、vLLM 与 Model Serving 调度。

### 5. 部署与端侧推理

- [模型部署：ONNX、Serving、CPU/GPU/NPU 与安卓本地推理](/posts/inference-deployment-edge/)：ONNX、Model Serving、CPU / GPU / NPU Inference、Android Local Inference。

## 学习建议

先理解「生成与 KV Cache」和「采样策略」，这是所有推理系统的共同基础；再读量化与 FlashAttention/PagedAttention 理解性能优化手段；最后读部署文章，把模型服务化与端侧落地串起来。
