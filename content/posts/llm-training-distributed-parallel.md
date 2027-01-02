---
title: "分布式训练：数据、张量、流水线与 ZeRO 并行"
date: 2026-12-31T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从单卡装不下、算不快两个问题出发，讲清数据并行、ZeRO/FSDP、张量并行、流水线并行与 3D 并行的切分方式、通信代价和显存估算。"
summary: "大模型训练需要同时解决单卡显存不足与集群算力利用率问题。本文沿着内存切分与计算切分两条线，梳理 DDP、ZeRO/FSDP、Megatron-LM 张量并行、GPipe/1F1B 流水线并行，以及怎么把它们组合成 3D 并行。"
categories: ["LLM Training"]
tags: ["分布式训练", "数据并行", "张量并行", "流水线并行", "ZeRO"]
series: ["LLM 训练"]
weight: 50
ShowToc: true
math: true
---

单卡训练大语言模型会遇到两个彼此独立的上限：**显存装不下模型状态与激活**，以及**计算速度不够快**。当模型从几亿参数走向几十亿、上百亿参数时，哪怕只看优化器状态，单张 80 GB GPU 也很快捉襟见肘。分布式训练的核心，就是把参数、梯度、优化器状态、激活或输入数据切开，分配给多张 GPU 协同完成同一次参数更新。

不同并行策略切的是不同的东西：数据并行复制模型、切分数据；ZeRO/FSDP 在数据并行之上切分模型状态；张量并行把单个矩阵乘法拆到多卡；流水线并行把不同层放到不同卡。理解每种策略“切了什么、通信什么、省了多少显存”，比记住缩写更重要。

## 1. 先算一笔显存账

设模型参数量为 \(N\)，训练使用混合精度 Adam：前向与反向的权重和梯度以 FP16/BF16 保存，另有一份 FP32 主权重，以及 Adam 的一阶、二阶矩。忽略激活与临时缓冲区，仅模型状态占用约为

\[
M_{\text{state}} \approx
\underbrace{2N}_{\text{FP16 权重}} +
\underbrace{2N}_{\text{FP16 梯度}} +
\underbrace{4N}_{\text{FP32 主权重}} +
\underbrace{4N + 4N}_{\text{Adam } m,v}
= 16N\ \text{bytes}.
\]

对 \(N=7\times 10^{9}\) 的模型，这一项约为 \(112\) GB，远超单张 80 GB 显卡；再加上每层保存的注意力与 MLP 激活，实际占用还要更高。这里还没有计入 KV Cache，因为训练通常不缓存历史 K/V。分布式训练的第一层动机，就是把这 \(16N\) 字节以及激活分散到多张卡上。

## 2. 数据并行与梯度同步

最直观的做法是 **Data Parallelism（DP）**：每张 GPU 保存一份完整模型，接收不同的 mini-batch 数据，各自完成前向与反向，得到本地梯度 \(g_i\)；随后对所有卡的梯度做一次 **all-reduce** 求平均，得到

\[
\bar{g} = \frac{1}{P}\sum_{i=1}^{P} g_i,
\]

其中 \(P\) 是数据并行路数。每张卡用同一个平均梯度更新各自相同的参数副本，因此训练结束后参数仍然一致。PyTorch 的 `DistributedDataParallel`（DDP）把梯度分桶、反向传播时异步触发 all-reduce，避免等所有梯度算完才通信。

数据并行实现简单、扩展性好，但它不减少单卡的模型状态显存：每张卡仍要放下完整的 \(16N\) 字节，因此它适合“模型能放进单卡、只是训练太慢”的场景。若每张卡还要保存一份完整优化器状态，80 GB 卡训练 7B 模型仍然会很紧张。于是有了在数据并行上切分模型状态的 ZeRO。

## 3. ZeRO 与 FSDP：切分优化器状态、梯度与参数

**ZeRO（Zero Redundancy Optimizer）** 把数据并行中每张卡重复保存的模型状态拆成 \(P\) 份，按阶段逐步切分：

- **Stage 1**：优化器状态（FP32 主权重、Adam 的一阶与二阶矩）分片保存，每张卡只维护 \(1/P\)。参数与梯度仍然完整复制。
- **Stage 2**：在 Stage 1 基础上，梯度也按元素分片，反向传播后不再需要完整梯度。
- **Stage 3**：参数本身也分片保存。前向与反向计算某一层时，通过 all-gather 临时收集该层参数，用完即释放；梯度则通过 reduce-scatter 归并到各自负责的分片。

以 Stage 3 为例，若忽略通信缓冲区和激活，模型状态显存从 \(16N\) 近似降到 \(16N/P\)：每张卡只存自己负责的那一份参数、梯度和优化器状态。计算时临时 all-gather 参数，所以通信量与计算量都会变化，但显存节省非常显著。PyTorch 的 **FSDP（Fully Sharded Data Parallel）** 是这一思路在 PyTorch 中的实现，按层或按 Transformer Block 包装模块，在前向/反向时逐层收集参数并在计算后释放。

ZeRO 的代价是通信更频繁：Stage 3 每层前向都要 all-gather 参数，反向需要 all-gather 参数并 reduce-scatter 梯度；如果互连带宽不足，通信会成为瓶颈。实际使用中通常配合梯度累积、通信与计算重叠（overlap），并在节点内与节点间选择不同的切分粒度。

## 4. 张量并行：把一次矩阵乘法拆到多卡

当单层参数就很大，或者希望多卡共同完成同一批数据的计算时，可以使用 **Tensor Parallelism（TP）**。Megatron-LM 给出了对 Transformer 很有效的切分方式：对一个线性层 \(Y=XW\)，其中 \(X\in\mathbb{R}^{b\times s\times k}\)、\(W\in\mathbb{R}^{k\times n}\)，有两种基本切法。

**列并行（column parallel）** 把权重按输出维度切成 \(P\) 份，\(W=[W_1,\dots,W_P]\)，每张卡计算 \(Y_i=XW_i\)，得到的局部输出在特征维拼接：

\[
Y = [Y_1, \dots, Y_P],\qquad Y_i\in\mathbb{R}^{b\times s\times n/P}.
\]

这种切法在输出后不需要立即通信，适合紧跟着激活函数或拆分的注意力头。**行并行（row parallel）** 把权重按输入维度切分，\(W=[W_1^\top,\dots,W_P^\top]^\top\)，每张卡拿到输入的一个分片 \(X_i\)，计算 \(Y_i=X_iW_i\)，最后通过 all-reduce 求和：

\[
Y = \sum_{i=1}^{P} X_i W_i.
\]

Megatron-LM 的 MLP 通常采用“第一个线性层列并行、第二个线性层行并行”的组合，中间只做一次 all-reduce；多头注意力则把注意力头分给不同 GPU。张量并行的通信发生在每层内部，通信量大、延迟敏感，因此一般限制在 NVLink/NVSwitch 连接的节点内，跨节点扩展性较差。

## 5. 流水线并行：按层切分，用 micro-batch 填满流水线

**Pipeline Parallelism（PP）** 把模型的 \(L\) 层按顺序切给 \(P\) 个 stage，每个 stage 只保存自己那几层的参数、梯度和优化器状态。一个 mini-batch 被切成 \(M\) 个 micro-batch，stage 之间按顺序传递激活。朴素按序执行会出现大量空闲等待：后面的 stage 要等前一个 stage 算完，前一个 stage 在反向时也要等后面传回梯度。

GPipe 的做法是先依次完成所有 micro-batch 的前向，再依次完成反向，并把梯度累积后在边界同步。空闲比例可由流水线气泡近似表示：

\[
\text{bubble fraction} \approx \frac{P-1}{M+P-1}.
\]

例如 \(P=8\)、\(M=32\) 时，气泡比例约为 \(7/39\approx 18\%\)；增加 micro-batch 数可以摊薄气泡，但也会增加激活显存。**PipeDream / 1F1B** 进一步采用“一前一后”（one forward, one backward）调度，让各 stage 交替执行前向与反向，减少同时在飞的激活数量，但需要处理参数版本与权重更新的同步问题。

流水线并行的优势是通信量小：stage 之间只传激活与梯度，且只在边界发生；缺点是气泡、调度复杂，以及每个 stage 的层数需要尽量均衡。它适合跨节点扩展，因为对带宽要求低于张量并行。

## 6. 3D 并行与组合方式

真实的大规模训练通常把三种维度组合起来：

\[
\underbrace{P_{\text{data}}}_{\text{数据并行/ZeRO}}
\times
\underbrace{P_{\text{tensor}}}_{\text{节点内张量并行}}
\times
\underbrace{P_{\text{pipeline}}}_{\text{跨节点流水线并行}}.
\]

例如一个由 8 个节点、每节点 8 张 GPU 组成的集群，可以在节点内使用张量并行 \(P_{\text{tensor}}=8\)，把不同层放到 \(P_{\text{pipeline}}=4\) 个流水线 stage，最后再用 \(P_{\text{data}}=2\) 路数据并行或 FSDP 切分剩余的状态。Megatron-LM 的后续工作系统讨论了这种组合、micro-batch 数量与通信重叠的配置。

| 策略 | 切分对象 | 单卡显存 | 主要通信 | 典型范围 |
| --- | --- | --- | --- | --- |
| DDP | 数据 | 不减少模型状态 | 反向梯度 all-reduce | 跨节点，模型能装下单卡时 |
| ZeRO / FSDP | 优化器状态、梯度、参数 | 近似按 \(1/P\) 降低 | all-gather、reduce-scatter | 跨节点 |
| 张量并行 | 单层权重矩阵、注意力头 | 降低单层参数与计算 | 每层 all-reduce | 节点内高带宽互连 |
| 流水线并行 | 不同层 | 降低模型层数占用 | stage 边界激活传递 | 跨节点，通信量较小 |

## 7. 工程取舍与限制

选择并行策略时，首先要看瓶颈是显存、计算还是通信。模型单卡放不下时，优先考虑 FSDP/ZeRO 或流水线并行；若单层计算太慢且节点内带宽充足，再用张量并行；数据并行用于把剩余节点填满。其次要关注激活显存：ZeRO 只切模型状态，不切激活，长序列或大 batch 下激活可能反而成为瓶颈，这时需要激活重计算（activation checkpointing）或序列并行。最后要区分训练与推理：训练关注梯度同步与全局 batch，推理则更关心 KV Cache 的显存与带宽，不能直接把训练并行方案照搬到服务部署。

分布式训练没有“最快”的单一方案，只有与集群拓扑、模型规模、序列长度和批大小匹配的方案。理解每种并行切分的是哪一份张量、通信发生在哪一层，才能在 OOM 或吞吐不达预期时快速定位问题。

## 参考资料

1. Shoeybi, M. et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. 2019. arXiv:1909.08053. https://arxiv.org/abs/1909.08053
2. Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*. SC 2020. arXiv:1910.02054. https://arxiv.org/abs/1910.02054
3. Huang, Y. et al. *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*. NeurIPS 2019. arXiv:1811.06965. https://arxiv.org/abs/1811.06965
4. Narayanan, D. et al. *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*. SC 2021. arXiv:2104.04473. https://arxiv.org/abs/2104.04473
5. PyTorch Documentation. *Distributed Data Parallel* 与 *Fully Sharded Data Parallel*. https://pytorch.org/docs/stable/distributed.html
