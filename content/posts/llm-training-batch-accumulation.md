---
title: "Batch Size、Micro Batch 与梯度累积"
date: 2026-12-30T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "厘清 Batch Size、Micro Batch Size 与 Gradient Accumulation 的定义和关系，解释梯度累积为何等价于大 batch，并给出正确缩放 loss、裁剪梯度与日志记录的 PyTorch 实现。"
summary: "显存限制的是单次前向/反向的 micro batch，而优化器看到的是有效 batch。本文推导三者关系，讨论显存、吞吐与优化步数的权衡，并总结梯度累积中最容易写错的细节。"
categories: ["LLM Training"]
tags: ["Batch Size", "梯度累积", "Micro Batch", "分布式训练"]
series: ["LLM 训练"]
weight: 20
ShowToc: true
math: true
---

训练日志里的 batch size 常指三个不同的量：单卡一次前向处理多少条序列、累积多少步更新一次参数、数据并行时有多少份模型副本。混用这些概念，会写出“显存没变但 loss 对不上”的代码。本文把 Batch Size、Micro Batch Size 与 Gradient Accumulation 拆开，解释它们与有效 batch 的关系，并讨论为什么梯度累积在多数情况下等价于大 batch，以及工程实现中的边界条件。分布式背景可参阅 [分布式训练](/posts/llm-training-distributed-parallel/)，学习率如何随 batch 调整可参阅 [优化器与学习率调度](/posts/llm-training-optimizers-schedule/)。

## 1. 三个量与有效 batch

**Micro Batch Size** \(B_{\text{micro}}\) 是单个设备一次前向和反向实际处理的样本数。它直接决定激活张量和中间结果的显存占用，也是显存不足时最先被缩小的量。这里的样本可以是定长 Token 序列，也可以是 Packing 后的一条拼接序列；比较不同实现时，用每条序列的 Token 数 \(T\) 换算成 Token 数更可靠。

**Gradient Accumulation Steps** \(A\) 是两次 `optimizer.step()` 之间执行的 micro-batch 数量。每个 micro-batch 都做前向、反向并把梯度累加到参数梯度缓冲区，但只有第 \(A\) 个 micro-batch 完成后才更新参数并清空梯度。

**Data Parallel Degree** \(D\) 是数据并行的副本数。每个副本持有完整模型，处理不同数据，反向结束后通过 all-reduce 汇总梯度。若没有数据并行，取 \(D=1\)。三者相乘得到有效 batch：

\[
B_{\text{eff}} = B_{\text{micro}} \times A \times D
\]

若每条序列长度为 \(T\)，一次优化器更新对应的 Token 数近似为：

\[
T_{\text{step}} = B_{\text{eff}} \times T
\]

这里的“近似”是因为 Loss Masking 或 padding 会让真正参与监督的 Token 少于 \(B_{\text{eff}}T\)。论文中的 batch size 常直接报告为 Token 数；复现实验时同时记录序列数和有效 Token 数，能避免很多歧义。比如 \(B_{\text{micro}}=4\)、\(A=8\)、\(D=8\) 时，\(B_{\text{eff}}=256\)；取 \(T=4096\)，每步约处理 1.05M 个 Token，100B Token 的训练约需 9.5 万个优化器步。

## 2. 梯度累积为什么等价于大 batch

先看目标函数。设训练集上的平均损失为：

\[
\mathcal{L}(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell_i(\theta)
\]

一次处理 \(B\) 个样本的大 batch 梯度是 \(g_B=\frac{1}{B}\sum_{i=1}^{B}\nabla_\theta \ell_i(\theta)\)。把同样本切成 \(A\) 个 micro-batch，每个含 \(B_m\) 个样本，并在每个 micro-batch 上计算平均损失：

\[
L_a(\theta)=\frac{1}{B_m}\sum_{i\in \mathcal{B}_a}\ell_i(\theta)
\]

只要在累积期间不更新参数，\(\theta\) 对所有 micro-batch 完全相同，于是：

\[
\frac{1}{A}\sum_{a=1}^{A}\nabla_\theta L_a(\theta)
=\frac{1}{A B_m}\sum_{a=1}^{A}\sum_{i\in \mathcal{B}_a}\nabla_\theta \ell_i(\theta)
=\frac{1}{B}\sum_{i=1}^{B}\nabla_\theta \ell_i(\theta)
\]

这正是大 batch 的梯度，其中 \(B=A B_m\)。所以每个 micro-batch 的 loss 要除以 \(A\) 再反向传播，或者先累加梯度、在更新前统一除以 \(A\)。如果损失使用 `reduction="sum"`，则只需在更新前除以总 Token 数或总样本数，不能再次除以 \(A\)。

数据并行时，DDP 在反向过程中对梯度做平均。设每个 rank 的局部累积梯度是 \(\frac{1}{A}\sum_a \nabla L_{d,a}\)，DDP 汇总后得到：

\[
\frac{1}{D}\sum_{d=1}^{D}\frac{1}{A}\sum_{a=1}^{A}\nabla L_{d,a}
\]

这正是全部 \(A\times D\) 个 micro-batch 的平均梯度。因此 DDP 本身已经处理了因子 \(D\)，代码里只需要正确除以 \(A\)，不要额外再除一次 \(D\)。在 DDP 中，前 \(A-1\) 个 micro-batch 可以用 `model.no_sync()` 跳过不必要的 all-reduce，只在最后一个 micro-batch 同步；不跳过也能得到正确梯度，只是通信次数变成 \(A\) 倍。

这个等价关系有几个前提：

1. **没有 BatchNorm**。BatchNorm 的均值和方差依赖当前 batch，切成 micro-batch 后统计量不同，累积出来的不是同一个函数。Transformer 使用 LayerNorm 或 RMSNorm，它们在单个 Token 的特征维上归一化，不跨样本耦合，因此满足条件。
2. **损失归一化一致**。若各 micro-batch 的有效 Token 数分别为 \(n_a\)，严格的全局 Token 平均应是 \(\sum_a n_a L_a / \sum_a n_a\)，而不是简单平均 \(L_a/A\)。定长 Packing 且掩码比例相近时，两者差距很小；提示词长度差异大时，应按 Token 数加权，或在数据加载阶段保证每个 micro-batch 的有效 Token 数接近。
3. **随机性与数值**。Dropout 的随机掩码、混合精度舍入、浮点加法顺序都会让结果不逐位相同；梯度累积改变的是计算图的分块方式和随机数消耗，不是数学定义。

## 3. 显存、吞吐与步数的权衡

梯度累积解决的是显存约束，而不是计算量。峰值激活显存主要由 \(B_{\text{micro}}\times T\) 决定；\(A\) 只让这些显存分 \(A\) 次复用，每次反向完成后计算图释放，再处理下一个 micro-batch。参数、梯度缓冲区和优化器状态（Adam 的一阶、二阶矩等）不随 \(A\) 线性增长，它们由模型参数量决定。因此，显存放不下大 batch 时，可以降低 \(B_{\text{micro}}\)、提高 \(A\) 来保持 \(B_{\text{eff}}\)。

吞吐方面，较大的 \(B_{\text{micro}}\) 通常能更好地填满 GPU，减少 kernel 启动和循环开销；但过大会 OOM。\(A\) 增加会带来额外的 Python 循环和访存，不过对总 FLOPs 的影响很小。要区分两种情形：总训练 Token 固定时，增大 \(B_{\text{eff}}\) 会减少优化器步数，可能影响收敛；若 \(B_{\text{eff}}\) 不变，只是把 \(B_{\text{micro}}\) 换小、\(A\) 换大，优化轨迹在数学上近似不变，但每步耗时可能因多次前向和通信而变化。若想同时保持显存和吞吐，可以配合激活重计算（activation checkpointing），用额外计算换出更大的 \(B_{\text{micro}}\)。

优化器步数满足：

\[
\text{steps}=\frac{\text{总 Token 数}}{B_{\text{eff}}\times T}
\]

所以把有效 batch 翻倍，步数减半。大 batch 每步的梯度噪声更小，但每步成本更高；当 batch 超过某个临界规模后，继续增大 batch 带来的步数收益递减，单位计算换来的收敛反而变差。这就是 large-batch 训练里“临界 batch size”的直觉。

## 4. 学习率与 batch size 的定性关系

梯度是样本梯度的平均，增大 batch 会降低其方差，使方向更稳定。因此在不少设置下，更大的 batch 可以配合更大的学习率，配合 warmup 往往还能减少达到目标 loss 的步数。但这不是一条普适公式：Goyal 等人在 ImageNet 上的线性缩放与 warmup 经验依赖具体模型和优化器；McCandlish 等人指出超过临界 batch 后收益递减；Shallue 等人系统比较后发现最优 batch 受模型、优化器和数据共同影响，不存在一个跨任务通用的最优值。对 LLM 而言，AdamW、数据分布、模型宽度和序列长度都会改变这个关系。

实践上更稳妥的做法是：改变 \(B_{\text{eff}}\) 时重新检查峰值学习率、warmup 长度、总步数和调度终点；把有效 batch 和训练 Token 数一起记录；用小规模消融验证，而不是直接把学习率乘以某个固定倍数。若 \(B_{\text{eff}}\) 固定，仅改变 \(B_{\text{micro}}\) 与 \(A\) 的拆分，通常不需要重新调学习率。

## 5. PyTorch 实现

下面是一个包含 DDP `no_sync`、梯度裁剪和 Token 加权日志的训练步示例。假设每个 micro-batch 的有效 Token 数相近，因此梯度按 \(1/A\) 缩放；日志按真实有效 Token 数加权。

```python
import contextlib
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

def train_step(model, data_iter, optimizer, scheduler, accum_steps, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    token_count = 0
    for micro in range(accum_steps):
        batch = next(data_iter)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        sync = (model.no_sync() if hasattr(model, "no_sync")
                and micro < accum_steps - 1 else contextlib.nullcontext())
        with sync:
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            (loss / accum_steps).backward()
        n = int(labels[:, 1:].ne(-100).sum())
        loss_sum += loss.detach().float().item() * n
        token_count += n
    # 累积完成后只裁剪一次全局梯度范数
    clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()  # 每个优化器步调用一次，而不是每个 micro-batch
    return loss_sum / max(token_count, 1)

# 外层伪代码：optimizer = AdamW(model.parameters(), ...)
# model = DDP(model, device_ids=[local_rank])  # 多卡时
# for step in range(total_steps):
#     train_step(model, data_iter, optimizer, scheduler, accum_steps, device)
```

这里 `hasattr(model, "no_sync")` 让同一段代码兼容普通单卡模型和 DDP。若使用混合精度，`GradScaler` 的 `scale`、`unscale_`、`step`、`update` 都应按“优化器步”调用：每个 micro-batch 对缩放后的 loss 做反向，累积完成后先 `scaler.unscale_(optimizer)`，再裁剪梯度，最后 `scaler.step(optimizer)` 与 `scaler.update()`。

## 6. 常见误区

- **只在日志里平均，没有在梯度里平均**：每个 micro-batch 的 loss 直接 `backward()`，最后没有除以 \(A\)，等于把学习率放大了 \(A\) 倍。
- **重复除以 \(A\)**：既在 loss 上除以 \(A\)，又在更新前把梯度除以 \(A\)，更新幅度变成期望值的 \(1/A\)。
- **在累积循环里 `zero_grad` 或 `step`**：前者会清掉已有梯度，后者让累积退化成普通小 batch。
- **每个 micro-batch 都裁剪梯度**：裁剪是非线性操作，逐 micro-batch 裁剪后累加，不等价于对累积梯度裁剪一次；正确位置是在所有反向完成、优化器更新之前。
- **日志用简单平均**：不同 micro-batch 的有效 Token 数不同，简单平均会偏向短样本或高掩码比例的 batch。
- **把 Dropout 和 BatchNorm 当成严格等价**：Transformer 没有 BatchNorm，但 Dropout 的随机性仍会使逐步结果不同；需要可复现时固定随机种子并接受浮点差异。
- **改变有效 batch 却不调整优化设置**：步数、学习率、warmup 和调度都要一起检查；梯度累积本身不会让模型“学到更多”。

## 参考资料

1. Priya Goyal, Piotr Dollár, Ross Girshick, et al. *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*. 2017. arXiv:1706.02677. https://arxiv.org/abs/1706.02677
2. Sam McCandlish, Jared Kaplan, Dario Amodei, OpenAI Dota Team. *An Empirical Model of Large-Batch Training*. 2018. arXiv:1812.06162. https://arxiv.org/abs/1812.06162
3. Christopher J. Shallue, Jaehoon Lee, Joseph Antognini, et al. *Measuring the Effects of Data Parallelism on Neural Network Training*. JMLR, 2019. arXiv:1811.03600. https://arxiv.org/abs/1811.03600
4. PyTorch Team. *Distributed Data Parallel*. PyTorch Documentation. https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
5. PyTorch Team. *Automatic Mixed Precision examples: Gradient Accumulation*. PyTorch Documentation. https://docs.pytorch.org/docs/stable/notes/amp_examples.html#gradient-accumulation
