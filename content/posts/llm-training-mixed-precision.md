---
title: "FP32、FP16、BF16 与混合精度训练"
date: 2026-12-30T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "比较 FP32、FP16、BF16 的位宽、指数位与尾数位，解释混合精度训练、FP32 主权重、Loss Scaling 与 BF16 稳定性的来源，并估算显存与说明 Checkpoint 的保存和恢复。"
summary: "低精度训练不是把所有权重换成 FP16 这么简单。本文从浮点格式出发，讲清 FP16 为什么需要动态 Loss Scaling、BF16 为什么通常不需要，以及混合精度下主权重、归约、显存与 Checkpoint 的工程细节。"
categories: ["LLM Training"]
tags: ["混合精度", "BF16", "FP16", "Loss Scaling", "Checkpoint"]
series: ["LLM 训练"]
weight: 40
ShowToc: true
math: true
---

现代大模型训练几乎不会让所有计算都停留在 FP32，但也很少把全部状态都压成 16 位。混合精度训练（Mixed Precision Training）的核心是让不同角色使用不同格式：矩阵乘用低精度换取带宽与 Tensor Core 吞吐，权重更新、优化器状态和敏感归约保留 FP32 以维持数值稳定。要理解这套设计，需要先看清 FP32、FP16、BF16 在表示范围与精度上的差异。分布式显存分片见 [分布式训练](/posts/llm-training-distributed-parallel/)，梯度累积与优化器设置可分别参阅 [梯度累积](/posts/llm-training-batch-accumulation/) 和 [优化器与学习率调度](/posts/llm-training-optimizers-schedule/)。

## 1. 三种浮点格式

对规格化数，浮点值可写为：

\[
x=(-1)^s\left(1+\frac{f}{2^m}\right)2^{e-b}
\]

其中 \(s\) 是符号位，\(e\) 是指数位对应的无符号整数，\(b\) 是指数偏置，\(f\) 是 \(m\) 位尾数。指数位决定动态范围，尾数位决定相对精度；隐含的前导 1 使有效精度为 \(m+1\) 位。三种格式的布局如下：

| 格式 | 符号位 | 指数位 | 尾数位 | 总位宽 | 指数偏置 | 典型表示能力 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FP32 | 1 | 8 | 23 | 32 | 127 | 最大约 \(3.4\times 10^{38}\)，相对分辨率 \(2^{-24}\approx 6.0\times 10^{-8}\) |
| FP16 | 1 | 5 | 10 | 16 | 15 | 最大 65504，最小规格化数 \(2^{-14}\approx 6.1\times 10^{-5}\)，相对分辨率 \(2^{-11}\approx 4.9\times 10^{-4}\) |
| BF16 | 1 | 8 | 7 | 16 | 127 | 最大约 \(3.39\times 10^{38}\)，最小规格化数约 \(1.18\times 10^{-38}\)，相对分辨率 \(2^{-8}\approx 3.9\times 10^{-3}\) |

FP16 用 10 位尾数换取比 BF16 高 \(2^3=8\) 倍的相对精度，但只有 5 位指数：超过 65504 就溢出为无穷，小于约 \(6\times 10^{-8}\) 的非规格化数下界就下溢为零。BF16 保留与 FP32 相同的 8 位指数，动态范围几乎一致，代价是尾数只有 7 位，精度比 FP16 粗，十进制有效数字大约只有两三位。深度学习通常对“范围”比对“极精细的小数位”更敏感：梯度可能跨越多个数量级，溢出与下溢会直接破坏训练，而少量舍入噪声往往可以被随机梯度和多步更新平均掉。这也是 BF16 能在不改变指数范围的情况下稳定训练的直觉。

## 2. 混合精度训练的基本做法

典型混合精度配方包含四层：

1. **低精度前向与反向**：线性层、注意力矩阵乘、卷积等计算密集型算子使用 FP16 或 BF16，输入被转换到低精度，利用 Tensor Core 并减少访存；累加通常在 FP32 中进行。
2. **FP32 主权重（master weights）**：优化器维护一份 FP32 权重，每次用低精度前向/反向得到梯度后，在 FP32 中完成参数更新，再把新权重转换为低精度供下一次前向使用。若直接在低精度权重上累加，学习率很小时更新量可能小于一个 ULP 而被舍入掉。例如权重约为 1 时，BF16 的相邻可表示数间隔约为 \(2^{-7}\approx 0.0078\)，而学习率 \(10^{-4}\) 量级的单步更新远小于半个间隔；没有 FP32 主权重，很多更新会静默消失。FP32 的间隔约为 \(2^{-23}\)，可以保留这些低位变化。
3. **FP32 的敏感运算与归约**：Softmax、LayerNorm/RMSNorm、损失函数、梯度范数、优化器的一阶与二阶矩通常用 FP32 计算或累加。低精度下大数相加容易吞掉小数，长归约还可能溢出；把损失与规约留在 FP32，是精度与稳定性的折中。
4. **策略化的类型转换**：框架通过算子级白名单决定哪些运算自动降到低精度。PyTorch 的 `torch.autocast` 把模型参数保留为 FP32，在前向执行时按需转换；Megatron-LM 等框架则常显式保存 BF16/FP16 计算权重与 FP32 主权重。两种实现的存储布局不同，但“计算用低精度、更新用 FP32”的原则一致。

## 3. FP16 Loss Scaling 与 GradScaler

FP16 的主要风险是梯度超出表示范围。反向传播中很多梯度绝对值很小，会下溢到 0；另一些梯度或乘积又可能超过 65504 变成 `inf`。Loss Scaling 的做法是在反向之前把损失乘以一个缩放因子 \(S\)：

\[
L'=S\cdot L,\qquad \frac{\partial L'}{\partial \theta}=S\frac{\partial L}{\partial \theta}
\]

反向得到的梯度整体放大了 \(S\) 倍，更容易落在 FP16 的正常范围内；在裁剪梯度或更新参数之前，需要把梯度除以 \(S\) 还原。合适的 \(S\) 取决于模型与训练阶段：太小仍会下溢，太大则溢出。动态 Loss Scaling 自动调整 \(S\)：先从一个较大的值开始；如果某步梯度出现 `inf` 或 `nan`，跳过这次参数更新以免污染权重，并把 \(S\) 调小；如果连续若干步没有溢出，就把 \(S\) 调大。PyTorch 的 `GradScaler` 默认从 \(2^{16}=65536\) 开始，连续 2000 步无溢出后倍增，遇到溢出则减半。

`GradScaler` 把缩放、解缩放、跳过更新和更新缩放因子封装在一起。关键在于：`scale(loss).backward()` 产生缩放后的梯度；`unscale_(optimizer)` 把梯度还原；梯度裁剪必须在解缩放之后、`step` 之前；最后由 `scaler.step(optimizer)` 决定是否真正更新，并用 `scaler.update()` 调整 \(S\)。若使用梯度累积，每个 micro-batch 都缩放 loss 并反向累积，但 `unscale_`、`step`、`update` 只在所有 micro-batch 完成后调用一次。

```python
import torch
from torch.amp import autocast, GradScaler

device = "cuda"
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
scaler = GradScaler(device, enabled=(dtype == torch.float16))

for batch in loader:
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    optimizer.zero_grad(set_to_none=True)
    with autocast(device_type=device, dtype=dtype):
        logits = model(input_ids)
        loss = causal_loss(logits, labels)
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    scheduler.step()
```

这段代码优先使用 BF16；只有在硬件不支持 BF16 时才退回 FP16 并启用 `GradScaler`。BF16 通常不需要 Loss Scaling，因为它的 8 位指数与 FP32 同宽，正常训练中的梯度范围和 FP32 基本一致，下溢与上溢风险大幅降低。注意“不需要缩放”不等于“可以全部用 BF16”：BF16 的尾数更少，主权重、优化器状态和关键归约仍应保留 FP32，否则长期累积的舍入误差仍可能损害收敛。

## 4. 显存节省的估算

设模型参数量为 \(P\)，按十进制 GB（\(10^9\) 字节）估算，忽略临时缓冲和通信。纯 FP32 加 Adam 的静态状态为：参数 \(4P\)、梯度 \(4P\)、一阶与二阶矩 \(8P\)，合计 \(16P\) 字节。混合精度下，若显式保存低精度计算权重 \(2P\)、FP32 主权重 \(4P\)、低精度梯度 \(2P\)、FP32 的 Adam 状态 \(8P\)，合计仍是 \(16P\)；若梯度保留 FP32，则为 \(18P\)。PyTorch 的 autocast 参数与梯度本身是 FP32，静态状态也约为 \(16P\)，低精度转换是算子执行时的临时行为。也就是说，**混合精度并不自动把参数和优化器状态的静态显存减半**；它最直接的节省来自激活和中间张量，每个元素从 4 字节降到 2 字节，同时矩阵乘吞吐提升。

例如取 \(P=1.3\times 10^9\)，FP32 静态状态 \(16P=20.8\) GB。假设某个配置下 FP32 激活占 10 GB，则总计约 30.8 GB；激活改为 BF16/FP16 后约 5 GB，混合精度静态仍按 20.8 GB 计，总计约 25.8 GB，节省约 5 GB；若梯度保留 FP32、静态变为 23.4 GB，则总计约 28.4 GB。激活在长序列或大 micro-batch 下占比更高，因此混合精度的收益也更明显。若想进一步降低静态显存，需要使用 [ZeRO/FSDP](/posts/llm-training-distributed-parallel/) 分片优化器状态、梯度与参数，或采用更低精度的优化器状态。

## 5. Checkpoint：保存内容与恢复

训练 Checkpoint 不是只保存模型权重。一个可恢复的完整检查点至少应包含：模型权重（需要继续训练时保存 FP32 主权重或明确的权重格式）、优化器状态（Adam 的 `exp_avg`、`exp_avg_sq`、step 和参数组）、学习率调度器状态、`GradScaler` 状态、全局步数与已消耗 Token/样本数、数据加载器或采样器的位置、Python/NumPy/PyTorch/CUDA 的随机数状态，以及模型配置、分词器和代码版本。若只保存 `model.state_dict()`，恢复后优化器矩 estimate 从零开始，损失常常出现明显反弹；若重新初始化调度器，还会重新执行 warmup 或重置余弦进度。

恢复时应按相同配置重建模型、优化器和调度器，依次加载各部分状态，把步数、已见 Token 数和采样位置恢复到断点，再继续训练；调度器应从全局步数继续，而不是从第 0 步重新计算。使用 FSDP/ZeRO 时，参数、梯度和优化器状态按 rank 分片，需要保存各分片或使用支持重分片的分布式检查点（例如 `torch.distributed.checkpoint`）；只让 rank 0 保存完整状态在分片场景下会丢失其它 rank 的 shard。大模型检查点体积很大，实践中使用异步保存、先写临时文件再原子重命名、保留最近若干个检查点，并定期做恢复演练。还要区分“Checkpoint 文件”与“激活重计算（activation checkpointing）”：后者在反向时重新计算前向激活，用计算换显存，不产生持久化文件。

## 6. 限制与实践建议

混合精度不是免费午餐：FP16 需要 Loss Scaling 并可能跳过更新步，BF16 的尾数精度较粗，低精度下的数值异常更难定位，部分自定义算子可能没有低精度 kernel 或必须保留 FP32；训练初期、损失缩放、梯度裁剪和优化器状态应保持 FP32 路径。FP16 与 BF16 的收益依赖硬件，Tensor Core 支持与否会显著影响吞吐。Checkpoint 的关键不是“保存得越频繁越好”，而是在故障恢复成本、存储带宽与训练停顿之间平衡，并确保所有状态能被一致恢复。更多精度与系统主题见 [LLM Training](/topics/llm-training/)。

## 参考资料

1. Paulius Micikevicius, Sharan Narang, Jonah Alben, et al. *Mixed Precision Training*. 2018. arXiv:1710.03740. https://arxiv.org/abs/1710.03740
2. Dhiraj Kalamkar, Dheevatsa Mudigere, Naveen Mellempudi, et al. *A Study of BFLOAT16 for Deep Learning Training*. 2019. arXiv:1905.12322. https://arxiv.org/abs/1905.12322
3. PyTorch Team. *Automatic Mixed Precision package - torch.amp*. PyTorch Documentation. https://docs.pytorch.org/docs/stable/amp.html
4. PyTorch Team. *Saving and Loading Models*. PyTorch Tutorials. https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
5. PyTorch Team. *Distributed Checkpoint*. PyTorch Documentation. https://docs.pytorch.org/docs/stable/distributed.checkpoint.html
