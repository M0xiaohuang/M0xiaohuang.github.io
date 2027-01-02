---
title: "Softmax 与交叉熵：语言模型的损失从何而来"
date: 2026-12-25T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 logits 到概率分布，推导 Softmax、交叉熵与困惑度，并解释最大似然为何导出 p - y 这样简洁的梯度。"
summary: "语言模型最后一步是把 logits 变成词表上的概率分布，并用交叉熵衡量预测与真实下一个 token 的差距。本文完整推导 Softmax 的数值稳定实现、交叉熵与最大似然的等价性、梯度 p - y 以及困惑度的含义，并给出 NumPy 与 PyTorch 对照代码。"
categories: ["LLM Fundamentals"]
tags: ["Softmax", "交叉熵", "最大似然", "困惑度", "损失函数"]
series: ["LLM 入门"]
weight: 30
ShowToc: true
math: true
---

语言模型的最后一层通常输出一个未经归一化的实数向量，称为 logits。在位置 \(t\)，模型根据前缀 \(x_{<t}\) 给出 \(z\in\mathbb{R}^{C}\)，其中 \(C\) 是词表大小或分类类别数。这个向量还不是概率：分量可正可负，和也不为 \(1\)。我们需要把它变成合法的概率分布，再用一个可优化的目标衡量它与真实下一个 token 的差距。Softmax 与交叉熵正是完成这两件事的标准组合，也是几乎所有语言模型预训练损失的核心。

## Softmax：从打分到概率

对 logits \(z=(z_1,\dots,z_C)\)，Softmax 定义为

\[
p_i=\operatorname{softmax}(z)_i=\frac{e^{z_i}}{\sum_{j=1}^{C}e^{z_j}},\qquad i=1,\dots,C.
\]

它的第一个性质是合法性：每一项都是正数，且所有分量之和为 \(1\)，因此 \(p\) 是定义在 \(C\) 个类别上的概率分布。第二个性质是保序：若 \(z_i>z_j\)，则 \(p_i>p_j\)，指数函数不会改变大小关系。第三个性质是平移不变性：
\[
\operatorname{softmax}(z+c\mathbf{1})=\operatorname{softmax}(z),
\]
因为分子分母同时乘上 \(e^c\)。这意味着模型真正确定的是各类别之间的相对差值，任意给所有 logits 加同一个常数不会改变预测分布；两个类别的 logit 相差 \(1\)，对应概率之比恒为 \(e\)。

有时我们会引入温度参数 \(T>0\)，令 \(p_i(T)=\exp(z_i/T)/\sum_j\exp(z_j/T)\)。当 \(T<1\) 时分布更尖锐，当 \(T>1\) 时更平坦；\(T\to 0\) 时趋近于在最大 logit 处取 \(1\) 的 one-hot 分布，\(T\to\infty\) 时趋近于均匀分布。注意温度缩放改变的是概率的陡峭程度，而前面的平移不变性说的是对所有 logit 加同一个常数，两者并不相同。

### 数值稳定实现

直接按定义计算会出问题。例如 float32 中 \(e^{100}\) 已经超过可表示范围，会变成无穷大，后续除法得到 NaN。由于平移不变性，可以先减去最大值：
\[
p_i=\frac{e^{z_i-m}}{\sum_{j=1}^{C}e^{z_j-m}},\qquad m=\max_j z_j.
\]
此时所有指数上的值都不超过 \(0\)，每个指数落在 \((0,1]\) 内，不会上溢；分母中至少有一项是 \(e^0=1\)，也不会为零。指数下溢为 \(0\) 最多让某些概率变成 \(0\)，不会破坏归一化。类似的技巧也用于对数概率：不先算出 \(p\) 再取对数，而是直接计算
\[
\log p_i = z_i - m - \log\sum_{j=1}^{C}e^{z_j-m},
\]
即 log-sum-exp 形式。对数域中的指数化在 PyTorch 中对应 `F.log_softmax`，而 `F.cross_entropy` 正是在内部组合了 log-softmax 与负对数似然，因此可以直接接收 logits。

### 一个具体数字例子

设三个类别的 logits 为 \(z=(2,0,-1)\)。先减去最大值 \(2\)，得到 \((0,-2,-3)\)，于是 \(e^0=1\)、\(e^{-2}\approx 0.1353\)、\(e^{-3}\approx 0.0498\)，和为 \(1.1851\)。归一化后

\[
p\approx(0.8438,\ 0.1142,\ 0.0420).
\]

直接计算 \([e^2,e^0,e^{-1}]\) 再除以它们的和 \(8.7569\)，结果完全一致。若真实类别是第 \(2\) 类（索引 \(1\)，logit 为 \(0\)），损失为 \(-\log 0.1142\approx 2.1698\)；若真实类别是第 \(1\) 类，损失只有 \(-\log 0.8438\approx 0.1698\)。模型给正确类别的概率越低，惩罚越大，这就是负对数似然“惩罚自信的错误”的直观含义。

## 交叉熵：衡量两个分布的差距

设真实分布为 \(q\)，模型预测分布为 \(p\)，交叉熵定义为
\[
H(q,p)=-\sum_{i=1}^{C}q_i\log p_i.
\]
在语言模型中，通常只有一个正确类别 \(y\)，真实分布是 one-hot 向量 \(q_i=\mathbf{1}[i=y]\)。求和只剩下一项：
\[
\mathcal{L}(z,y)=-\log p_y=-z_y+\log\sum_{j=1}^{C}e^{z_j}.
\]
这就是多分类交叉熵在 one-hot 标签下的形式。它关于 \(z\) 是凸函数，且当模型把正确类别的概率推向 \(1\) 时损失趋于 \(0\)。更一般地，若真实标签是软分布（例如标签平滑后的分布），交叉熵对各类别按 \(q_i\) 加权：
\[
H(q,p)=H(q)+D_{\mathrm{KL}}(q\,\|\,p).
\]
第一项是真实分布的熵，只与数据有关；两类分布差异越小，KL 散度越小。因此最小化交叉熵等价于让预测分布尽量接近真实分布。

二分类是另一个常用特例。用 sigmoid 把标量 logit \(z\) 变成 \(p=\sigma(z)=1/(1+e^{-z})\)，二元交叉熵为
\[
\mathcal{L}(z,y)=-\left[y\log p+(1-y)\log(1-p)\right]=\log(1+e^{z})-yz,
\]
第二种写法避免了 \(\log 0\)，实现上通常用 softplus 计算。它也可以看作两个类别共用对称参数时的多分类交叉熵。语言模型在完整词表上做多分类，因此主要使用前面的多分类形式；在奖励模型或辅助二分类头中则会看到二元交叉熵。

## 与最大似然估计的等价性

上一篇文章把语言模型的训练目标写成自回归负对数似然。若把每个位置视为在词表上的一个分类问题，那么每个位置的负对数似然正是交叉熵，整个序列的损失就是各位置交叉熵的平均：
\[
\mathcal{L}(\theta)=-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).
\]
从最大似然估计的角度看，给定独立同分布（或按序列切分）的训练数据，最大化数据对数似然就是最小化该经验交叉熵。梯度下降真正需要的不是“交叉熵”这个名称，而是它对 logits 的导数；下面会看到，这个导数形式异常简洁。

## 梯度推导：为什么是 p - y

固定一个样本，损失为 \(\mathcal{L}=-\sum_i y_i\log p_i\)。把 \(p_i\) 的 Softmax 表达式代入并利用 \(\sum_i y_i=1\)：
\[
\mathcal{L}=-\sum_i y_i z_i+\log\sum_{j=1}^{C}e^{z_j}.
\]
对 logit \(z_k\) 求偏导，第一项给出 \(-y_k\)，第二项给出 \((\sum_j e^{z_j})^{-1}e^{z_k}=p_k\)，因此
\[
\frac{\partial \mathcal{L}}{\partial z_k}=p_k-y_k,\qquad \nabla_z\mathcal{L}=p-y.
\]
这个结果也可从 Softmax 的雅可比矩阵推出。对 \(p_i=e^{z_i}/S\) 求导得
\[
\frac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j),
\]
即雅可比矩阵为 \(J=\operatorname{diag}(p)-pp^\top\)。链式法则给出 \(\nabla_z\mathcal{L}=J^\top\nabla_p\mathcal{L}\)。由于 \(\nabla_p\mathcal{L}\) 的分量是 \(-y_i/p_i\)，代入后同样得到 \(p-y\)，两种推导互相印证。

这个梯度的解释很直接：若模型认为某类概率为 \(p_k\)，而目标为 \(y_k\)，梯度就是两者之差。预测概率过高的类别得到正梯度，梯度下降会压低其 logit；预测不足的类别得到负梯度，其 logit 会被推高。当 \(p=y\) 时梯度为零；每个分量的绝对值不超过 \(1\)，所以 Softmax 加交叉熵本身不会产生饱和型的小梯度。若损失对 \(T\) 个位置取平均，则每个位置的梯度再乘以 \(1/T\)；PyTorch 中 `F.cross_entropy` 默认的 `reduction="mean"` 正是对所有样本取平均。一个常见的向量 - 雅可比积视角是：Softmax 的 VJP 为 \(J^\top g=\operatorname{diag}(p)g-p(p^\top g)=p\odot(g-\bar{g})\)，其中 \(\bar{g}=p^\top g\)。

## 困惑度：损失的指数化

在语言模型中，交叉熵常被换算为困惑度（Perplexity, PPL）：
\[
\mathrm{PPL}=\exp\left(\mathcal{L}\right)=\exp\left(-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t})\right).
\]
它表示模型在每一步平均面对的“有效候选数”。若模型对每个位置都均匀猜测 \(C\) 个类别，则 \(p=1/C\)，困惑度恰为 \(C\)；预测越准确，困惑度越低。在上面的单 token 例子里，如果把正确类别的概率 \(0.1142\) 视为平均预测概率，则 \(\mathrm{PPL}=1/0.1142\approx 8.76\)，与 \(e^{2.1698}\) 一致。需要注意，困惑度依赖分词器和词表：不同分词方案切出的 token 数不同，PPL 不能直接横向比较；需要跨分词器比较时，常用按字节归一化的指标。困惑度只是评测语言建模能力的一个代理，与下游任务表现并非单调对应。

## 代码：NumPy 手写与 PyTorch 对照

下面用 NumPy 手写数值稳定的 Softmax 与交叉熵，并计算损失对 logits 的梯度：

```python
import numpy as np

def log_softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)          # 减去最大值，防止上溢
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))

z = np.array([[2.0, 0.0, -1.0]])                     # (batch=1, classes=3)
target = np.array([1])                               # 正确类别索引为 1
logp = log_softmax(z)
p = np.exp(logp)
loss = -logp[np.arange(len(target)), target].mean()  # 负对数似然（平均）
grad = (p - np.eye(z.shape[-1])[target]) / len(target)  # dL/dz，形状 (1, 3)
print(p.round(4), loss.round(4), grad.round(4))
# [[0.8438 0.1142 0.042 ]] 2.1698 [[ 0.8438 -0.8858  0.042 ]]
```

PyTorch 中同样的计算只需一行损失函数，反向传播由 autograd 完成：

```python
import torch
import torch.nn.functional as F

z = torch.tensor([[2.0, 0.0, -1.0]], requires_grad=True)
target = torch.tensor([1])
loss = F.cross_entropy(z, target)   # 输入是 logits，不是概率；默认对 batch 取平均
loss.backward()
print(loss.item(), z.grad)
# 2.1698..., tensor([[ 0.8438, -0.8858,  0.0420]])
```

如果已经得到概率而不是 logits，应使用 `F.nll_loss(torch.log(p), target)` 或先显式取对数；直接把概率传给 `F.cross_entropy` 会得到错误结果，因为该函数期望未归一化的 logits，内部会再做一次 log-softmax。处理变长序列时，可用 `ignore_index=-100` 让填充位置不参与损失；多标签任务则使用 `F.binary_cross_entropy_with_logits`。

## 两个常见变体：标签平滑与温度缩放

标签平滑（label smoothing）把 one-hot 目标改成软目标：
\[
y_i^{\mathrm{LS}}=(1-\varepsilon)y_i+\frac{\varepsilon}{C},
\]
然后计算交叉熵。它抑制模型对训练标签过度自信，起到正则化作用，在部分分类和机器翻译模型中有效。对语言模型而言，词表很大，平滑会把概率质量分散到所有 token，是否有利取决于任务与数据规模，需要实验验证。

温度缩放（temperature scaling）是在 Softmax 前把 logits 除以一个标量 \(T\)。在模型校准中，\(T\) 通常在验证集上拟合，用来让置信度更接近真实正确率；它不改变 argmax，因此不影响贪心预测的类别。在文本生成中，同样的操作也用于采样，用来调节输出的随机性，但这里 \(T\) 是人为设定的解码超参数。两者形式相同、目的不同，阅读文献时要注意区分。

## 参考资料

1. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/
2. Bridle, J. S. (1990). Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition. In *Neurocomputing*, NATO ASI Series, Springer.
3. Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. arXiv:1512.00567. https://arxiv.org/abs/1512.00567
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. arXiv:1706.04599. https://arxiv.org/abs/1706.04599
5. PyTorch Documentation. *CrossEntropyLoss*. https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
