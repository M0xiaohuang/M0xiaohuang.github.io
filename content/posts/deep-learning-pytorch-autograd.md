---
title: "PyTorch Tensor、Autograd 与计算图"
date: 2026-12-27T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 Tensor 的布局与设备出发，理解 PyTorch 动态计算图、反向传播、梯度累积以及 no_grad、detach 和自定义 Function 的使用边界。"
summary: "梳理 PyTorch Tensor 的 shape、dtype、device、view 与广播规则，并结合数值例子讲清 Autograd 的动态计算图、梯度累积、原地操作陷阱与自定义 autograd.Function。"
categories: ["Deep Learning & Engineering"]
tags: ["PyTorch", "Autograd", "计算图", "自动微分"]
series: ["深度学习与工程"]
weight: 10
ShowToc: true
math: true
---

训练一个神经网络，框架至少要回答两个问题：数据怎样表示和搬运，梯度怎样从损失传回参数。PyTorch 用 Tensor 表示前者，用 Autograd 自动完成后者的计算。本文属于[深度学习与工程](/topics/deep-learning-engineering/)专题，先梳理 Tensor 的语义，再沿着一次前向和反向传播看动态计算图如何工作。

## 1. Tensor：shape、dtype、device 与布局

Tensor 是带形状、数据类型和设备信息的多维数组。一次运算通常要求 shape 可广播、dtype 和 device 兼容，否则 PyTorch 会报错或按规则提升类型。把张量从 CPU 移到 CUDA 设备后才能由 GPU 内核计算；模型参数与输入必须在同一设备上，混合设备会直接报错。`dtype` 影响显存占用、数值范围和精度，例如 FP32、FP16、BF16 与 INT8 面向不同场景，混合精度训练则通过 autocast 等机制在计算时自动选用低精度，并保留必要的 FP32 参数与累加。

shape 是逻辑视图，stride 决定元素在内存中的实际排布。`view` 只改变 shape 和 stride，要求张量连续（contiguous）；`reshape` 在可行时复用 `view`，不可行时复制数据。例如把形状为 (2, 3, 4) 的张量展平为 (2, 12) 时，如果它来自 `transpose` 等非连续操作，`reshape` 可能产生新内存，之后原地写入原张量不会同步到新张量。广播从尾部维度对齐：形状 (32, 1, 128) 与 (1, 8, 128) 相加得到 (32, 8, 128)，长度为 1 的维度被扩展，逻辑上不复制数据；若对应维度既不相同也没有一个为 1，就不能广播。

常用创建方式包括 `torch.tensor`、`torch.zeros`、`torch.randn` 等；Tensor 支持索引、切片、逐元素运算和矩阵乘法。理解 strided 布局还有助于解释为什么 `transpose` 后的张量可能不连续，以及为什么某些操作需要先调用 `.contiguous()`。`requires_grad=True` 表示需要为这个张量记录梯度，通常只设置在模型参数和需要求导的输入上。浮点张量才能要求梯度，整数张量不能。一个运算的输出只有在任一输入需要梯度时才会被记录进计算图。

```python
import torch

x = torch.randn(32, 1, 128, requires_grad=True)
w = torch.randn(1, 8, 128)
y = x + w
print(y.shape, y.requires_grad)  # torch.Size([32, 8, 128]) True
```

## 2. Autograd 与动态计算图

PyTorch 采用 define-by-run：前向执行时，每个依赖需要梯度的运算都会在后台记录成一个节点，节点之间的边表示数据依赖，最终形成有向无环图（DAG）。`grad_fn` 指向创建当前张量的反向函数，例如加法、乘法和幂运算分别对应 `AddBackward0`、`MulBackward0`、`PowBackward0`。图的叶子是用户直接创建的张量（`is_leaf=True`，如模型参数），非叶子张量保存 `grad_fn`。默认只有叶子张量会保留 `.grad`；若需要查看中间张量的梯度，可调用 `retain_grad()`，但会增加显存。反向传播结束后，中间结果的图通常会被释放，以节省内存。

从数学上看，反向传播计算的是标量损失 \(L\) 对参数的梯度。设某一步的雅可比矩阵为 \(J=\partial y/\partial x\)，给定上游向量 \(v=\partial L/\partial y\)，Autograd 求的是向量-雅可比积 \(J^T v\)，并不显式构造 \(J\)。反向模式在一次前向和一次反向中得到所有参数的梯度，计算量通常只是前向的常数倍，因此特别适合“输入维度很高、输出是标量损失”的神经网络训练；若输出维度远大于输入，前向模式可能更合适。

设 \(z=(xw+b)^2\)。给定 \(x=2,w=3,b=1\)，先算 \(y=xw+b=7\)，再算 \(z=y^2=49\)。由链式法则：

\[
\frac{\partial z}{\partial w}=2y\cdot x=28,\quad
\frac{\partial z}{\partial b}=2y=14,\quad
\frac{\partial z}{\partial x}=2y\cdot w=42.
\]

对应代码如下：

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
y = x * w + b
z = y ** 2
z.backward()
print(x.grad, w.grad, b.grad)  # tensor(42.) tensor(28.) tensor(14.)
print(y.grad_fn, z.grad_fn)    # <AddBackward0 ...> <PowBackward0 ...>
```

若只想要梯度而不写入 `.grad`，可以用 `torch.autograd.grad(z, [x, w, b])`；它返回一组梯度，不会修改叶子的 `.grad`。反向传播默认把梯度累加到 `.grad` 而不是覆盖，这是支持梯度累积的基础，也意味着训练循环必须显式清零。典型的梯度累积骨架如下（假设 micro-batch 数能被累积步数整除）：

```python
optimizer.zero_grad(set_to_none=True)
for i, (xb, yb) in enumerate(loader):
    loss = criterion(model(xb), yb) / accum_steps
    loss.backward()
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

这里把每次的损失除以累积步数，使多个 micro-batch 的梯度平均后等效于一个更大的 batch。`set_to_none=True` 会把 `.grad` 置为 `None`，通常比写入全零更省时省内存。

## 3. no_grad 与 detach

评估和推理只需要前向结果，不需要构建计算图。`with torch.no_grad():` 临时关闭梯度记录，减少显存和计算开销；它不会冻结参数，只是让块内运算不产生 `grad_fn`。`tensor.detach()` 则返回一个与源张量共享存储、但 `requires_grad=False` 的新张量，从而切断梯度路径，常见于固定目标网络、缓存特征或把数值当作常数。`tensor.data` 也返回共享存储的对象，但它绕过版本计数和 Autograd 的保护，容易掩盖原地修改问题，不应作为 `detach()` 的替代。若要真正冻结参数，应设置 `param.requires_grad_(False)`，并在优化器中排除它们或确保不会被更新。另外，`model.eval()` 与 `torch.no_grad()` 解决的是不同问题：前者切换 Dropout、BatchNorm 等层的训练/推理行为，后者关闭自动求导；推理时通常两者一起使用。

## 4. 自定义 autograd.Function

当 PyTorch 没有合适的组合算子，或需要手写更高效的前向与反向时，可以继承 `torch.autograd.Function`。`forward` 计算输出，并用 `ctx.save_for_backward` 保存反向需要的张量；`backward` 接收来自上游的 `grad_output`，返回对每个输入的梯度，非张量输入对应返回 `None`。例如实现 \(y=x^2\)，反向必须乘以上游梯度：

```python
class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * 2 * x

x = torch.tensor([-2.0, 3.0], requires_grad=True)
y = Square.apply(x)
y.sum().backward()
print(x.grad)  # tensor([-4.,  6.])
```

`backward` 返回的梯度形状要与输入一致；返回张量的数量也要与 `forward` 的输入数量匹配。现代 PyTorch 还支持用 `setup_context` 拆分 `forward` 与上下文保存，便于把自定义函数嵌入更复杂的变换。

## 5. 常见陷阱

- **忘记清零梯度**：`loss.backward()` 累加 `.grad`，循环中不调用 `optimizer.zero_grad()` 会让多步梯度叠加，等效步长和方向失控。
- **非标量输出直接反向**：`out.backward()` 只接受标量，向量输出必须提供与输出同形的 `grad_outputs`，如 `out.backward(torch.ones_like(out))`，这计算的是雅可比-向量积 \(J^T v\)。
- **原地操作**：叶子张量在 `requires_grad=True` 时不能直接做原地修改；对反向还要用到的非叶子张量做原地写入，也会触发版本号检查或得到错误梯度。尽量用 out-of-place 操作，必要时先 `clone()`。
- **计算图未释放**：把带梯度的张量长期存进列表会保留整个计算图；推理时忘记 `no_grad`、或在日志里保留带梯度的 loss 引用，也容易造成显存上涨。

## 小结

Tensor 提供形状、类型和设备一致的数值容器，Autograd 在前向过程中动态记录依赖，并在反向时按链式法则计算向量-雅可比积。理解叶子张量、`grad_fn`、梯度累积、`no_grad`/`detach` 的边界以及原地操作的限制，是读懂训练循环和排查梯度问题的前提。下一步可以继续阅读[神经网络、Linear Layer、激活函数与优化器](/posts/deep-learning-neural-network/)，把优化器如何消费这些梯度串起来。

## 参考资料

1. PyTorch Core Team. *torch.Tensor*. PyTorch Documentation, 2026. https://pytorch.org/docs/stable/tensors.html
2. PyTorch Core Team. *Autograd mechanics*. PyTorch Documentation, 2026. https://pytorch.org/docs/stable/notes/autograd.html
3. PyTorch Core Team. *Automatic differentiation package - torch.autograd*. PyTorch Documentation, 2026. https://pytorch.org/docs/stable/autograd.html
4. PyTorch Core Team. *Extending PyTorch*. PyTorch Documentation, 2026. https://pytorch.org/docs/stable/notes/extending.html
5. Goodfellow, I., Bengio, Y., Courville, A. *Deep Learning*. MIT Press, 2016. https://www.deeplearningbook.org/
