---
title: "神经网络、Linear Layer、激活函数与优化器"
date: 2026-12-28T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 Linear Layer、激活函数、初始化到优化器与正则化，拆解神经网络的基本组件，并用 PyTorch 训练一个两层 MLP 说明完整训练循环。"
summary: "梳理神经网络的核心组成：Linear Layer 的维度与参数量、激活函数为何必要、Xavier/He 初始化、SGD/Adam/AdamW，以及 Dropout 与 BatchNorm，并给出一个两层 MLP 的训练示例。"
categories: ["Deep Learning & Engineering"]
tags: ["神经网络", "PyTorch", "激活函数", "优化器", "初始化"]
series: ["深度学习与工程"]
weight: 20
ShowToc: true
math: true
---

神经网络可以看成若干可微函数层与非线性激活的交替堆叠。训练过程则是：用前向传播得到预测和损失，用反向传播求梯度，再由优化器更新参数。本文属于[深度学习与工程](/topics/deep-learning-engineering/)专题，聚焦这套流程里最常用的组件及其工程细节；自动微分的机制已在 [PyTorch Tensor、Autograd 与计算图](/posts/deep-learning-pytorch-autograd/)中讨论。

## 1. 从 Linear Layer 开始

线性层（全连接层）对输入做仿射变换：

\[
y=xW^{T}+b,
\]

其中 \(x\in\mathbb{R}^{B\times d_{\text{in}}}\)，权重 \(W\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}\)，偏置 \(b\in\mathbb{R}^{d_{\text{out}}}\)，输出 \(y\in\mathbb{R}^{B\times d_{\text{out}}}\)。PyTorch 的 `nn.Linear(d_in, d_out)` 按 \(W\) 的形状保存参数，因此前向里出现转置；批量输入的第一维 \(B\) 只是批大小，不参与参数共享。可训练参数数量为

\[
\#\text{params}=d_{\text{in}}d_{\text{out}}+d_{\text{out}},
\]

若 `bias=False` 则减去偏置项。例如 \(784\to 10\) 的层有 \(784\times 10+10=7850\) 个参数。一次前向本质上是矩阵乘法，实际执行会调用高度优化的 GEMM 内核，而不是逐元素循环；这也是后面讨论 GPU 性能的起点。

如果把多个线性层直接堆叠而不加激活，它们的复合仍是线性变换：\(W_2(W_1x)=(W_2W_1)x\)，两层不比一层表达更多。非线性激活正是打破这一点的关键。理论上，含足够多隐藏单元的非线性前馈网络可以逼近紧集上的连续函数，但可表达不等于容易训练。

## 2. 激活函数：引入非线性与塑造梯度

常见激活函数各有取舍：

- **Sigmoid**：\(\sigma(z)=1/(1+e^{-z})\)，输出在 (0,1)，适合二分类概率或门控，但两端饱和、导数接近 0，深层网络容易出现梯度消失；输出均值不为 0 也会让优化更慢。
- **Tanh**：\(\tanh(z)\)，输出 (-1,1) 且零中心，比 Sigmoid 更利于优化，但饱和区同样存在梯度消失。
- **ReLU**：\(\max(0,z)\)，正区间导数为 1，计算便宜、缓解正区间梯度消失，并产生稀疏激活；负区间导数为 0，若大量神经元长期落在负区，可能出现“死亡 ReLU”。Leaky ReLU、GELU 等是对这一问题的改进。
- **GELU**：\(z\Phi(z)\)，其中 \(\Phi\) 是标准正态分布的累积分布函数；曲线平滑，在 Transformer 的 FFN 中广泛使用。

## 3. 初始化：让信号在前向和反向中保持尺度

初始化决定了网络的初始信号方差。假设线性层输入各分量独立、均值 0、方差 \(\sigma_x^2\)，权重独立同分布、均值 0、方差 \(\sigma_W^2\)，偏置为 0，则

\[
\operatorname{Var}(y_i)=\sum_{j=1}^{d_{\text{in}}}\operatorname{Var}(W_{ij}x_j)
=d_{\text{in}}\sigma_W^2\sigma_x^2.
\]

要让前向输出方差与输入一致，需要 \(\sigma_W^2=1/d_{\text{in}}\)。反向传播乘的是 \(W^T\)，同理还希望信号按 \(d_{\text{out}}\) 保持，于是 Glorot/Xavier 初始化取两者的折中：

\[
\sigma_W^2=\frac{2}{d_{\text{in}}+d_{\text{out}}},
\]

均匀版本为 \(W\sim U[-\sqrt{6/(d_{\text{in}}+d_{\text{out}})},\sqrt{6/(d_{\text{in}}+d_{\text{out}})}]\)。它适合 Sigmoid、Tanh 等饱和激活。ReLU 会把约一半输入置零，相当于每一层少传播一半方差，He/Kaiming 初始化因此把方差放大一倍：

\[
\sigma_W^2=\frac{2}{d_{\text{in}}}.
\]

在 PyTorch 中，`nn.init.xavier_uniform_` 与 `nn.init.kaiming_normal_` 分别对应上述思路；初始化过大或过小都会让激活和梯度随层数指数级放大或衰减，深层网络尤其敏感。

## 4. 优化器：SGD、Adam 与 AdamW

优化器根据梯度更新参数。最基本的 SGD 为

\[
\theta_{t+1}=\theta_t-\eta g_t,
\]

其中 \(g_t=\nabla_\theta L_t\)，\(\eta\) 是学习率；加入动量后，它会对历史梯度做指数平均，减少震荡。Adam 进一步估计梯度的一阶矩和二阶矩，并对偏差做修正，为不同参数自适应地缩放步长。AdamW 则把权重衰减从梯度更新中解耦，直接对参数施加衰减，通常比在 Adam 中把 L2 正则混入梯度更干净。

实践中，Adam/AdamW 因对学习率不那么敏感而常用于 Transformer 和快速原型，SGD 加动量在部分卷积网络上仍有竞争力；不存在脱离数据、批次大小和模型的“默认最优优化器”，学习率、预热和衰减策略往往比换优化器更关键。优化器状态占用的显存会在 GPU 与性能建模文章中计算。

## 5. Dropout 与 BatchNorm

**Dropout** 在训练时以概率 \(p\) 随机把激活置零，并把保留的元素乘以 \(1/(1-p)\)，使输出的期望不变；推理时关闭 Dropout，直接使用完整网络。它可看作训练大量共享参数的子网络并做集成，常被用作正则化手段。

**BatchNorm** 对一个批次内每个通道做标准化：先减均值、除标准差，再乘可学习的缩放 \(\gamma\)、加偏移 \(\beta\)；训练时使用当前批次的统计量，推理时使用滑动平均的统计量。它让各层输入分布更稳定、常允许更大学习率，但效果依赖批大小，且在小批量或序列长度变化时可能不稳定。LayerNorm 改为在单样本的特征维上归一化，更适合变长序列和 Transformer。

## 6. 一个两层 MLP 的训练示例

下面用 PyTorch 在一个二维非线性分类的合成数据集上训练两层 MLP：输入是平面上的点，标签由点是否落在单位圆外决定，因此线性模型无法分开。这个例子只用于展示组件如何串起来，不是实验结论；数据、超参数和结果都不代表真实任务的表现。

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
n = 512
x = torch.randn(n, 2)
y = ((x[:, 0] ** 2 + x[:, 1] ** 2) > 1.0).long()
perm = torch.randperm(n)
tr, va = perm[:400], perm[400:]

model = nn.Sequential(
    nn.Linear(2, 64),
    nn.ReLU(),
    nn.Linear(64, 2),
)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)

for epoch in range(200):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(x[tr]), y[tr])
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(x[va])
        val_loss = loss_fn(logits, y[va]).item()
        val_acc = (logits.argmax(1) == y[va]).float().mean().item()
    if (epoch + 1) % 50 == 0:
        print(epoch + 1, f"train_loss={loss.item():.3f}",
              f"val_loss={val_loss:.3f}", f"val_acc={val_acc:.3f}")
```

模型先 `Linear(2, 64)` 加 ReLU，再 `Linear(64, 2)` 输出两个类别的 logits，交叉熵损失内部完成 log-softmax，这个 MLP 共有 322 个参数。训练循环展示四个动作：`model.train()` 启用 Dropout/BatchNorm 的训练行为（本例虽未使用，但这是规范），`zero_grad` 清空上一步梯度，前向与 `backward` 计算梯度，`optimizer.step()` 更新参数。验证阶段切换 `model.eval()` 并用 `torch.no_grad()` 关闭计算图，只监控不更新。

## 7. 过拟合与训练/验证集

训练损失持续下降但验证损失回升，通常说明模型开始记忆训练集的噪声，即过拟合；两条损失都高则更可能是欠拟合或优化不足。应保留独立验证集做模型选择和早停，测试集只在最后评估。缓解过拟合的常见手段包括增加数据、数据增强、权重衰减、Dropout、减小模型容量和早停，但都要以验证集表现为准。示例中同时打印训练损失和验证指标，就是为了避免只看训练集得出过于乐观的结论。

从线性层到非线性激活，再到初始化、优化器和归一化，每个组件都在回答两个问题：信号能否稳定传播，梯度能否有效更新。GPU 如何执行这些矩阵运算，见 [GPU 架构、CUDA 基础与显存](/posts/deep-learning-gpu-cuda/)。

## 参考资料

1. Goodfellow, I., Bengio, Y., Courville, A. *Deep Learning*. MIT Press, 2016. https://www.deeplearningbook.org/
2. Glorot, X., Bengio, Y. *Understanding the difficulty of training deep feedforward neural networks*. AISTATS, 2010. https://proceedings.mlr.press/v9/glorot10a.html
3. He, K., Zhang, X., Ren, S., Sun, J. *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*. ICCV, 2015. arXiv:1502.01852. https://arxiv.org/abs/1502.01852
4. Kingma, D. P., Ba, J. *Adam: A Method for Stochastic Optimization*. ICLR, 2015. arXiv:1412.6980. https://arxiv.org/abs/1412.6980
5. Loshchilov, I., Hutter, F. *Decoupled Weight Decay Regularization*. ICLR, 2019. arXiv:1711.05101. https://arxiv.org/abs/1711.05101
6. PyTorch Core Team. *torch.nn*. PyTorch Documentation, 2026. https://pytorch.org/docs/stable/nn.html
