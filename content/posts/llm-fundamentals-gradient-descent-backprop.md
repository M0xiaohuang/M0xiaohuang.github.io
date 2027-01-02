---
title: "梯度下降与反向传播：神经网络如何学习"
date: 2026-12-25T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从梯度下降、mini-batch 与链式法则出发，推完两层 MLP 的反向传播公式，并用 NumPy 手写梯度与有限差分校验。"
summary: "神经网络的学习由两个问题组成：往哪个方向更新参数，以及如何高效算出这个方向。本文讲清梯度下降的更新规则与 batch 选择，用计算图和向量-雅可比积解释反向传播，完整推导两层 MLP 的权重梯度，并讨论梯度消失、梯度爆炸与梯度裁剪。"
categories: ["LLM Fundamentals"]
tags: ["梯度下降", "反向传播", "优化器", "梯度裁剪", "深度学习"]
series: ["LLM 入门"]
weight: 40
ShowToc: true
math: true
---

神经网络的学习可以概括为两个问题：第一，给定当前参数，往哪个方向调整才能让损失下降；第二，参数有数百万乃至数千亿个时，如何高效地算出这个方向。梯度下降回答了第一个问题，反向传播回答了第二个问题。二者结合，构成了今天所有大模型训练循环的骨架。

## 梯度下降：沿最陡方向走一小步

设模型参数为 \(\theta\in\mathbb{R}^{P}\)，损失函数为 \(\mathcal{L}(\theta)\)。梯度 \(\nabla\mathcal{L}(\theta)\) 指向函数增长最快的方向，因此沿负梯度方向移动一小步可以让损失下降。梯度下降的更新规则为

\[
\theta_{k+1}=\theta_k-\eta\,\nabla\mathcal{L}(\theta_k),
\]

其中 \(\eta>0\) 是学习率（learning rate）。从一阶泰勒展开看，\(\mathcal{L}(\theta-\eta g)\approx\mathcal{L}(\theta)-\eta\|g\|^2\)，只要步长足够小，损失就会下降。学习率过小，收敛缓慢，训练预算内走不到好区域；学习率过大，可能越过谷底导致震荡甚至发散。实际训练常配合学习率调度，例如先 warmup 再按余弦或反平方根衰减。

根据每次更新使用多少样本来估计梯度，可以区分三种形式：

- **Batch 梯度下降**：使用整个训练集计算精确梯度。方向准确，但每次更新代价极高，且在大数据集上通常没有必要。
- **随机梯度下降（SGD）**：每次只用一个样本估计梯度。单步便宜，梯度噪声大，但在非凸问题中噪声反而可能帮助逃离尖锐极小值和鞍点。
- **Mini-batch 梯度下降**：每次采样一小批 \(B\) 个样本，用 \(\frac{1}{B}\sum_{i=1}^{B}\nabla\ell(\theta;x_i,y_i)\) 估计梯度。只要样本是随机抽样的，它就是总体梯度的无偏估计；方差随 \(B\) 增大而下降，同时矩阵运算可以并行。深度学习与 LLM 训练几乎都采用这种方式，只是 LLM 的一个“样本”往往是一整段 token 序列。若显存不足，可以用梯度累积模拟更大的 batch。

## 计算图、链式法则与反向传播

神经网络是许多函数的复合，标量损失可以写成计算图：叶子节点是输入和参数，中间节点是矩阵乘法、加法、激活、Softmax 等操作，根节点是损失。给定输入后，前向传播（forward）按拓扑顺序算出每个节点的值，并保存反向传播需要的中间结果。

若 \(y=f(x)\) 且 \(L=g(y)\)，链式法则给出
\[
\frac{\partial L}{\partial x}=\frac{\partial L}{\partial y}\frac{\partial y}{\partial x}.
\]
反向传播从 \(\partial L/\partial L=1\) 开始，沿计算图逆拓扑顺序把上游梯度乘以当前节点的局部导数，累积到每个输入上。这样做复用中间梯度，避免把复合函数展开后指数级重复求导。

### 向量 - 雅可比积的视角

把节点 \(f:\mathbb{R}^{n}\to\mathbb{R}^{m}\) 的雅可比矩阵记为 \(J\in\mathbb{R}^{m\times n}\)，其中 \(J_{ij}=\partial f_i/\partial x_j\)。已知上游梯度 \(v=\partial L/\partial y\in\mathbb{R}^{m}\)，则
\[
\frac{\partial L}{\partial x}=J^{\top}v\in\mathbb{R}^{n}.
\]
这个运算称为向量 - 雅可比积（Vector-Jacobian Product, VJP）：输入一个向量，输出雅可比转置与它的乘积。关键在于，反向传播从不需要显式构造 \(J\)；每个算子只需实现“给定 \(v\)，返回 \(J^\top v\)”的高效规则。例如对逐元素函数 \(y=\sigma(x)\)，雅可比是对角矩阵，VJP 就是 \(v\odot\sigma'(x)\)；对线性层 \(y=Wx+b\)，VJP 分别是 \(W^\top v\) 和 \(v\)，都只是矩阵乘法。

这也解释了为什么反向传播对神经网络特别高效：标量损失对应 \(m=1\)，反向模式自动微分的代价大约是一次前向传播的常数倍，与参数个数 \(P\) 无关。若改用前向模式，则需要为每个输入方向单独计算，代价随 \(P\) 增长。PyTorch 的 autograd 会记录前向过程中的算子，反向时依次调用它们的 VJP 并把梯度累加到需要求导的张量上。代价是内存：前向的中间激活必须保留到反向，长序列或大模型下这成为瓶颈，工程上会用激活重计算（gradient checkpointing）以时间换空间。

## 两层 MLP 的梯度推导

下面用一个带 Softmax 输出的两层 MLP 把公式落到具体形状上。设一个 batch 有 \(B\) 个样本，输入 \(X\in\mathbb{R}^{B\times d_{\mathrm{in}}}\)，隐藏层宽度为 \(h\)，类别数为 \(C\)，参数为
\[
W_1\in\mathbb{R}^{d_{\mathrm{in}}\times h},\quad b_1\in\mathbb{R}^{h},\quad W_2\in\mathbb{R}^{h\times C},\quad b_2\in\mathbb{R}^{C}.
\]
标签 \(Y\in\mathbb{R}^{B\times C}\) 是 one-hot 矩阵。前向计算为
\[
A=XW_1+\mathbf{1}b_1^\top,\qquad H=\sigma(A),\qquad Z=HW_2+\mathbf{1}b_2^\top,\qquad P=\operatorname{softmax}(Z),
\]
其中 Softmax 对每一行单独进行。损失是批内平均交叉熵：
\[
L=-\frac{1}{B}\sum_{b=1}^{B}\log P_{b,y_b}.
\]
这里 \(\sigma\) 是逐元素激活函数，\(\mathbf{1}\) 是全 \(1\) 列向量，偏置通过广播加到每一行。

反向传播按与计算图相反的顺序进行。首先对 logits 求导，利用 [Softmax 与交叉熵](/posts/llm-fundamentals-softmax-cross-entropy/) 中得到的结论，每一行的梯度是该行概率减去 one-hot 标签，再除以 \(B\)：
\[
G_Z=\frac{\partial L}{\partial Z}=\frac{1}{B}(P-Y)\in\mathbb{R}^{B\times C}.
\]
接着对 \(Z=HW_2+\mathbf{1}b_2^\top\) 求导。对于 \(Z_{bc}=\sum_k H_{bk}(W_2)_{kc}+(b_2)_c\)，有
\[
\frac{\partial L}{\partial W_2}=H^\top G_Z\in\mathbb{R}^{h\times C},\qquad
\frac{\partial L}{\partial b_2}=\sum_{b=1}^{B}(G_Z)_{b,:}\in\mathbb{R}^{C},
\]
\[
G_H=\frac{\partial L}{\partial H}=G_Z W_2^\top\in\mathbb{R}^{B\times h}.
\]
偏置对所有样本共享，因此其梯度要把 batch 维度加起来；这也和维度匹配的要求一致：\(H^\top G_Z\) 的形状必须等于 \(W_2\) 的形状。

再穿过逐元素激活 \(H=\sigma(A)\)，雅可比是对角的，逐元素相乘即可：
\[
G_A=\frac{\partial L}{\partial A}=G_H\odot\sigma'(A)\in\mathbb{R}^{B\times h}.
\]
最后对第一层：
\[
\frac{\partial L}{\partial W_1}=X^\top G_A\in\mathbb{R}^{d_{\mathrm{in}}\times h},\qquad
\frac{\partial L}{\partial b_1}=\sum_{b=1}^{B}(G_A)_{b,:}\in\mathbb{R}^{h},
\]
\[
\frac{\partial L}{\partial X}=G_A W_1^\top\in\mathbb{R}^{B\times d_{\mathrm{in}}}.
\]
最后一项在对下一层或输入表示求梯度时会用到。检查每个梯度的形状与对应参数一致，是手写反向传播时最实用的排错方法。另外，PyTorch 的 `nn.Linear` 把权重存成 \((d_{\mathrm{out}},d_{\mathrm{in}})\) 并计算 \(XW^\top\)，与这里 \(XW_1\) 的约定互为转置；自己实现时务必统一约定。

## 梯度消失、梯度爆炸与梯度裁剪

把反向传播串起来看，深层网络的梯度是许多雅可比矩阵的乘积。若这些矩阵的奇异值普遍小于 \(1\)，乘积会指数衰减，靠近输入层的梯度趋近于零，称为梯度消失（vanishing gradient）；若普遍大于 \(1\)，乘积会指数增长，称为梯度爆炸（exploding gradient）。以 sigmoid 为例，\(\sigma'(x)\le 0.25\)，每一层至少乘上 \(0.25\)，几十层之后梯度就小到无法更新早期参数；循环网络在时间维度上反复乘以同一权重矩阵，也会出现同样问题。梯度爆炸则会让更新步长失控，表现为损失突然变成 NaN 或剧烈震荡。

实践中有一组标准对策：用 ReLU/GELU 等非饱和激活、使用残差连接（He et al., 2016）和归一化层改善梯度传播、配合 Xavier/He 初始化控制权重尺度，以及使用梯度裁剪。全局范数梯度裁剪的规则是
\[
g\leftarrow
\begin{cases}
g, & \|g\|_2\le c,\\
\dfrac{c}{\|g\|_2}\,g, & \|g\|_2>c,
\end{cases}
\]
其中 \(g\) 是所有参数梯度拼接成的向量，\(c\) 是阈值。裁剪保持梯度方向不变，只限制其长度，PyTorch 中对应 `torch.nn.utils.clip_grad_norm_`，Transformer 训练脚本里通常会显式设置它。Adam、AdamW 等自适应优化器也是大规模训练中的常见选择，它们按参数维护梯度的一阶与二阶矩估计，但核心输入仍然是反向传播算出的梯度；本文不展开。

## 代码：手写反向传播并用有限差分校验

下面的 NumPy 例子实现了上面的两层 MLP（tanh 激活加 Softmax 交叉熵），并用手写公式计算梯度，再用中心差分校验其中一个元素：

```python
import numpy as np

rng = np.random.default_rng(0)
B, d_in, h, C = 4, 5, 6, 3
X = rng.normal(size=(B, d_in))
Y = np.eye(C)[rng.integers(0, C, size=B)]        # one-hot 标签，(B, C)
W1 = rng.normal(scale=0.5, size=(d_in, h)); b1 = np.zeros(h)
W2 = rng.normal(scale=0.5, size=(h, C));    b2 = np.zeros(C)

def forward(X, W1, b1, W2, b2):
    A = X @ W1 + b1                              # (B, h)
    H = np.tanh(A)
    Z = H @ W2 + b2                              # (B, C)
    Z = Z - Z.max(axis=1, keepdims=True)         # 数值稳定的 log-softmax
    logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    loss = -(logp * Y).sum() / B
    return loss, (X, H, np.exp(logp))

def backward(cache, W2):
    X, H, P = cache
    GZ = (P - Y) / B                             # dL/dZ，(B, C)
    dW2 = H.T @ GZ                               # (h, C)
    db2 = GZ.sum(axis=0)                         # (C,)
    GH = GZ @ W2.T                               # (B, h)
    GA = GH * (1 - H**2)                         # tanh'(A) = 1 - tanh(A)^2
    dW1 = X.T @ GA                               # (d_in, h)
    db1 = GA.sum(axis=0)                         # (h,)
    return dW1, db1, dW2, db2

loss, cache = forward(X, W1, b1, W2, b2)
grads = backward(cache, W2)

# 用中心差分数值校验 dW1[0, 0]
eps = 1e-6
W1[0, 0] += eps; lp, _ = forward(X, W1, b1, W2, b2)
W1[0, 0] -= 2 * eps; lm, _ = forward(X, W1, b1, W2, b2)
W1[0, 0] += eps
num = (lp - lm) / (2 * eps)
print("解析梯度:", grads[0][0, 0], "数值梯度:", num)
```

解析梯度与数值梯度应在 \(10^{-8}\) 量级内一致。把 `forward` 换成 PyTorch 实现后，`loss.backward()` 会自动完成上面整段 `backward` 的工作，`optimizer.step()` 则执行参数更新；手写一遍的意义在于确认自己理解每个梯度的来源和形状。

## 参考资料

1. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0
2. LeCun, Y., Boser, B., Denker, J. S., Henderson, D., Howard, R. E., Hubbard, W., & Jackel, L. D. (1989). Backpropagation Applied to Handwritten Zip Code Recognition. *Neural Computation*, 1(4), 541–551. https://doi.org/10.1162/neco.1989.1.4.541
3. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/
4. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. arXiv:1412.6980. https://arxiv.org/abs/1412.6980
5. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. arXiv:1211.5063. https://arxiv.org/abs/1211.5063
6. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. arXiv:1512.03385. https://arxiv.org/abs/1512.03385
