---
title: "Adam、AdamW、学习率调度与梯度裁剪"
date: 2026-12-30T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从梯度裁剪、Adam 的一阶与二阶矩及偏差修正出发，推导 AdamW 的解耦权重衰减，讨论 warmup、step/cosine/inverse-sqrt 调度及 LLM 训练中的常用配置。"
summary: "Adam 的自适应预条件让优化更稳，但 L2 正则与权重衰减并不等价。本文比较 Adam 与 AdamW，给出学习率调度和梯度裁剪的公式、PyTorch 实现与调参直觉。"
categories: ["LLM Training"]
tags: ["AdamW", "学习率调度", "梯度裁剪", "Weight Decay"]
series: ["LLM 训练"]
weight: 30
ShowToc: true
math: true
---

优化器决定了参数如何根据梯度移动，学习率与调度决定每一步走多远，梯度裁剪则限制最坏情况下的更新幅度。三者共同影响预训练能否稳定收敛。本文从梯度裁剪与 Adam 的矩估计出发，解释 AdamW 为什么把权重衰减从梯度中解耦，并整理常见的学习率调度、warmup 和工程配置。Batch 与梯度累积的关系见 [Batch Size、Micro Batch 与梯度累积](/posts/llm-training-batch-accumulation/)，混合精度下的梯度缩放见 [FP32、FP16、BF16 与混合精度训练](/posts/llm-training-mixed-precision/)。

## 1. 梯度裁剪

设第 \(t\) 步的梯度为 \(g_t\)，把所有参数张量的梯度拼接成一个向量，其全局二范数为：

\[
\|g_t\|_2=\sqrt{\sum_i \|g_{t,i}\|_2^2}
\]

按范数裁剪（gradient clipping by norm）定义为：

\[
\tilde{g}_t=g_t\cdot\min\left(1,\frac{c}{\|g_t\|_2+\varepsilon}\right)
\]

其中 \(c\) 是裁剪阈值，\(\varepsilon\) 是避免除零的小常数。当梯度范数超过 \(c\) 时，所有梯度按同一个比例缩小，方向不变；没有超过时保持不变。PyTorch 的 `torch.nn.utils.clip_grad_norm_` 计算的是所有参数梯度的全局范数，返回裁剪前的范数，适合记录到日志里观察梯度尖峰。

裁剪的动机是抑制偶发的大梯度：坏 batch、长序列、数值误差或学习率偏高都可能让某一步梯度突然变大，若不限制，Adam 的二阶矩也会被这一步放大，之后更新可能变得过小。全局裁剪比逐张量裁剪更常用，因为逐张量裁剪会改变不同参数之间的相对尺度，相当于改变更新方向。阈值不是越小越稳：长期把梯度压得很小，会降低有效步长，使训练变慢；若日志里频繁触发裁剪，应检查数据、损失、学习率和精度，而不是继续调低阈值。训练时应在所有反向完成之后、优化器 `step` 之前裁剪；使用混合精度时先解缩放（unscale），使用梯度累积时只在累积完成后的更新前裁剪一次。

## 2. Adam：一阶矩、二阶矩与偏差修正

Adam 为每个参数维护两个指数移动平均。记 \(g_t\) 为第 \(t\) 步梯度，\(\beta_1,\beta_2\in[0,1)\)：

\[
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t
\]

\[
v_t=\beta_2 v_{t-1}+(1-\beta_2)(g_t\odot g_t)
\]

\(m_t\) 是梯度的一阶矩（动量）估计，\(v_t\) 是逐元素平方梯度的二阶矩估计，\(\odot\) 表示逐元素相乘。初始化 \(m_0=v_0=0\) 时，前几步的移动平均会偏向零。假设梯度分布近似平稳，则：

\[
\mathbb{E}[m_t]=(1-\beta_1^t)\mathbb{E}[g],\qquad \mathbb{E}[v_t]=(1-\beta_2^t)\mathbb{E}[g^2]
\]

因此 Adam 做偏差修正：

\[
\hat{m}_t=\frac{m_t}{1-\beta_1^t},\qquad \hat{v}_t=\frac{v_t}{1-\beta_2^t}
\]

参数更新为逐元素运算：

\[
\theta_t=\theta_{t-1}-\eta_t\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon}
\]

其中 \(\eta_t\) 是学习率，默认常用 \(\beta_1=0.9\)、\(\beta_2=0.999\)、\(\varepsilon=10^{-8}\)。直观上，分子提供带动量的下降方向，分母按每个坐标的梯度均方根做归一化，使不同尺度的坐标获得更均衡的更新；这也让 Adam 对梯度的整体缩放不那么敏感。代价是每个参数要保存 \(m\) 和 \(v\) 两份状态，通常用 FP32 存储，即 8 字节/参数，加上参数、梯度和主权重，静态显存相当可观。

大模型训练中常见 \(\beta_2=0.95\) 而不是 0.999，使二阶矩更快响应近期梯度，减少历史梯度对当前更新的拖累；代价是方差估计更嘈杂。这是经验选择，不是固定规则。

## 3. AdamW：解耦的权重衰减

Weight Decay 常被当作正则化，但 Adam 里加 L2 惩罚和真正的权重衰减并不等价。若采用 L2 正则，损失变为：

\[
\mathcal{L}_\lambda(\theta)=\mathcal{L}(\theta)+\frac{\lambda}{2}\|\theta\|_2^2
\]

梯度随之变为 \(g_t^{\lambda}=g_t+\lambda\theta_{t-1}\)。这个 \(\lambda\theta_{t-1}\) 会进入 \(m_t\) 和 \(v_t\)，再被 \(\sqrt{\hat{v}_t}\) 逐坐标缩放。结果是：历史梯度大的坐标，其衰减项被除以较大的分母，实际衰减反而更弱；衰减强度与梯度历史耦合在一起。

AdamW 把权重衰减从梯度计算中拆出来，更新写成：

\[
\theta_t=\theta_{t-1}-\eta_t\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon}+\lambda\theta_{t-1}\right)
\]

等价地：

\[
\theta_t=(1-\eta_t\lambda)\theta_{t-1}-\eta_t\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon}
\]

这样每一步先按 \(1-\eta_t\lambda\) 收缩参数，再叠加自适应梯度更新。衰减系数只由学习率和 \(\lambda\) 决定，不受某个坐标的梯度大小影响；学习率调度也会自然地调节实际衰减速度。Loshchilov 与 Hutter 在 2019 年指出，这种解耦形式让权重衰减和优化器的自适应缩放分开，在多个任务上改善了泛化，也让超参数的含义更清晰。

实践上通常不对 bias、LayerNorm/RMSNorm 的缩放参数做 weight decay，因为它们更适合保持原尺度；PyTorch 中通过参数组把它们设为 `weight_decay=0.0`。注意经典 `torch.optim.Adam` 的 `weight_decay` 是往梯度里加 L2，使用解耦衰减时应选择 `torch.optim.AdamW`，而不是简单地把 L2 系数调大。

## 4. 学习率调度与 Warmup

学习率 \(\eta_t\) 是每一步的步长。调度器在总训练步数 \(T\) 内改变它，常见形式有以下几类：

- **常数**：\(\eta_t=\eta_{\max}\)，实现最简单，但对训练末期的最优收敛不一定友好。
- **阶梯衰减**：每隔固定步数或指定里程碑乘以 \(\gamma\)，例如 \(\eta_t=\eta_{\max}\gamma^{\lfloor t/s\rfloor}\)。它在衰减点不连续，但容易控制训练阶段。
- **余弦衰减**：先 warmup，再平滑下降到最小学习率：
  \[
  \eta_t=\eta_{\min}+\frac{1}{2}(\eta_{\max}-\eta_{\min})\left(1+\cos\left(\pi\frac{t-T_w}{T-T_w}\right)\right)
  \]
  其中 \(T_w\) 是 warmup 步数，\(t\in[T_w,T]\)；训练结束后保持 \(\eta_{\min}\)。余弦形状使前期下降慢、后期下降快，通常取 \(\eta_{\min}\) 为峰值学习率的 5% 到 10%。SGDR 最早系统提出带重启的余弦退火，现代 LLM 更常用单周期余弦。
- **平方根倒数衰减**：\(\eta_t=\eta_0/\sqrt{t/t_0}\)。原始 Transformer 使用了一个把 warmup 和平方根倒数合并的公式：
  \[
  \eta_t=d_{\text{model}}^{-0.5}\min\left(t^{-0.5},\,t\,T_w^{-1.5}\right)
  \]
  其中 \(t\ge 1\)，第一项是衰减阶段，第二项是线性 warmup 阶段。这个公式把学习率与模型宽度 \(d_{\text{model}}\) 绑定，是很多后续工作的起点。

Warmup 指训练最初若干步把学习率从较小值逐渐升到峰值，通常是线性升温：

\[
\eta_t=\eta_{\max}\frac{t}{T_w},\qquad 1\le t\le T_w
\]

它的动机是降低训练初期的不稳定性：此时动量与二阶矩估计还不可靠，模型也尚未进入稳定的损失区域，直接用峰值学习率更新可能造成不可逆的偏离。大 batch、高学习率、深模型和混合精度训练往往更依赖 warmup。但 warmup 不是万能的，也不能替代合适的学习率；过长会浪费早期的训练预算，过短则可能压不住早期尖峰。调参时 warmup 应按优化器更新步计数，而不是按 micro-batch 数或 Token 数，否则开启梯度累积后 warmup 会被意外拉长。

## 5. 常见超参数关系与 LLM 配置

许多公开的 LLM 训练配方落在同一族：`AdamW`，\(\beta=(0.9,0.95)\) 或 \((0.9,0.999)\)，\(\varepsilon=10^{-8}\)，weight decay 约 0.1（bias 和归一化参数除外），全局梯度范数裁剪阈值 1.0，线性 warmup 后接余弦衰减，最终学习率约为峰值的 10%。这些数值是常见起点，不是跨模型定律；实际峰值学习率、warmup 长度和 weight decay 要随模型规模、有效 batch、数据量和训练步数调整。

几条调参直觉：

- **学习率是最敏感的超参数**。过高常见 loss 尖峰、梯度范数爆炸甚至发散；过低则收敛慢，训练预算内可能欠拟合。改变有效 batch 时，应同时检查学习率、warmup 和总步数。更大的 batch 通常意味着更低的梯度噪声，可能允许更大的学习率，但收益受临界 batch 限制，不能简单套用固定倍数。
- **\(\beta_2\) 影响稳定性与适应性**。0.95 对新近梯度更敏感，0.999 更平滑；数据噪声大或 batch 大时可以尝试较小 \(\beta_2\)，但要观察 loss 波动。\(\varepsilon\) 通常保持默认，设置过大可能在二阶矩很小时压制更新。
- **Weight decay 与学习率耦合**。峰值学习率越大，同样的 \(\lambda\) 每一步收缩越强，因此二者要一起看。对 embedding、归一化参数是否做衰减是另一项设计选择，应在小规模实验里固定其他变量比较。
- **梯度裁剪阈值看分布**。1.0 是常见的全局范数阈值；日志中应同时记录裁剪前范数和触发比例。若尖峰频繁，先排查数据异常、学习率和数值精度，再考虑阈值是否合理。
- **调度器绑定总步数**。余弦调度以 \(T\) 为终点，中途改变总步数会让衰减曲线突变；从 checkpoint 恢复时也要恢复优化器和调度器状态，否则 warmup 或余弦会重新开始。

## 6. PyTorch 实现

下面的代码把参数分成 decay 与 no-decay 两组，使用 AdamW、线性 warmup 加余弦衰减、全局梯度裁剪。`LambdaLR` 在初始化时以“已完成的步数”为 0 计算一次学习率，因此 lambda 里加 1，保证第一个优化器步使用 \(1/T_w\) 而不是 0。

```python
import math
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

def warmup_cosine(step, total_steps, warmup_steps, min_ratio=0.1):
    # step 从 1 开始：第 1 步学习率为 peak / warmup_steps
    if step <= warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    return min_ratio + 0.5 * (1 - min_ratio) * (1 + math.cos(math.pi * progress))

def build_optimizer(model, lr=3e-4, weight_decay=0.1):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias"):
            no_decay.append(p)       # 1D 归一化权重与 bias
        else:
            decay.append(p)
    return AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), eps=1e-8,
    )

optimizer = build_optimizer(model)
total_steps, warmup_steps = 10000, 500
scheduler = LambdaLR(
    optimizer,
    lr_lambda=lambda done: warmup_cosine(done + 1, total_steps, warmup_steps),
)

for batch in loader:
    optimizer.zero_grad(set_to_none=True)
    loss = compute_loss(model, batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
```

若开启混合精度，应在 `clip_grad_norm_` 之前调用 `scaler.unscale_(optimizer)`，然后 `scaler.step(optimizer)` 和 `scaler.update()`；若开启梯度累积，上述裁剪、`optimizer.step()` 和 `scheduler.step()` 都只在一个有效 batch 完成时执行一次。调度器和优化器的超参数没有脱离模型与数据的绝对最优值；把它们当作一组相互约束的杠杆，比记住某个“万能配置”更有用。更多训练主题见 [LLM Training](/topics/llm-training/)。

## 参考资料

1. Diederik P. Kingma, Jimmy Ba. *Adam: A Method for Stochastic Optimization*. 2015. arXiv:1412.6980. https://arxiv.org/abs/1412.6980
2. Ilya Loshchilov, Frank Hutter. *Decoupled Weight Decay Regularization*. 2019. arXiv:1711.05101. https://arxiv.org/abs/1711.05101
3. Ilya Loshchilov, Frank Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts*. 2017. arXiv:1608.03983. https://arxiv.org/abs/1608.03983
4. Ashish Vaswani et al. *Attention Is All You Need*. 2017. arXiv:1706.03762. https://arxiv.org/abs/1706.03762
5. Razvan Pascanu, Tomas Mikolov, Yoshua Bengio. *On the difficulty of training recurrent neural networks*. 2013. arXiv:1211.5063. https://arxiv.org/abs/1211.5063
6. PyTorch Team. *AdamW*. PyTorch Documentation. https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
