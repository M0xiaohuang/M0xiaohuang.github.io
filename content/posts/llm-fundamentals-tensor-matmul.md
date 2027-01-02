---
title: "Tensor、矩阵乘法与张量运算：LLM 计算的基本单位"
date: 2026-12-26T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "掌握张量的 rank、shape、dtype 与 device，理解矩阵乘法、广播、einsum 与形状变换，并追踪一次 Attention 的完整形状流。"
summary: "LLM 的每一层计算最终都落在张量运算上，其中绝大多数计算量来自矩阵乘法。本文梳理张量基础、矩阵乘法的维度规则、广播陷阱、einsum 与 reshape/transpose/stack/concat，并用 PyTorch 追踪简化 Attention 与 Linear 层的张量形状，解释矩阵乘法为何是 LLM 的主要计算来源。"
categories: ["LLM Fundamentals"]
tags: ["张量", "矩阵乘法", "einsum", "广播机制", "Attention"]
series: ["LLM 入门"]
weight: 50
ShowToc: true
math: true
---

如果把 LLM 的训练和推理摊开来看，几乎每一步都在操作张量：输入 token 变成嵌入矩阵，线性层做矩阵乘法，注意力计算相似度并加权求和，损失函数在词表维度上归一化。模型结构千变万化，最终落到底层都是少数几种张量运算。熟悉张量的形状规则，不仅能读懂论文里的公式，也是调试模型时最可靠的工具——大多数实现错误最终都会表现为某个中间张量的形状对不上。

## Tensor 基础：rank、shape、dtype 与 device

张量（Tensor）是标量、向量、矩阵向高维的自然推广。描述一个张量通常需要四个属性：

- **rank（阶数）**：张量的维度个数。标量 rank 为 \(0\)，形状是空元组；向量 rank 为 \(1\)，形状 \((d,)\)；矩阵 rank 为 \(2\)，形状 \((m,n)\)；带 batch 和序列维度的隐藏状态通常是 rank \(3\)，形状 \((B,T,d)\)。
- **shape**：每个维度的大小。规则是“从右往左”读：\((B,T,d)\) 表示 \(B\) 个样本、每个样本 \(T\) 个位置、每个位置 \(d\) 维特征。
- **dtype**：元素的数据类型。LLM 中常见 `float32`（4 字节）、`bfloat16` 与 `float16`（各 2 字节）。`bfloat16` 保留与 `float32` 相同的 8 位指数，动态范围大、较少上溢，但尾数精度低，因此常与 `float32` 主权重配合做混合精度训练。
- **device**：张量所在的设备，例如 CPU 或某块 GPU。参与同一运算的张量必须位于同一设备，否则 PyTorch 会报错。

此外，张量在内存中按一定步长（stride）排列。`transpose`、`permute` 通常只改变步长而不复制数据，返回的是非连续视图；`view` 要求内存连续，而 `reshape` 在需要时会自动复制一份。执行 `permute` 之后若想再用 `view` 合并维度，通常要先调用 `contiguous()`，或者直接使用 `reshape`。

## 矩阵乘法：维度规则与语义

矩阵乘法是 LLM 中最核心的运算。对 \(A\in\mathbb{R}^{m\times k}\) 和 \(B\in\mathbb{R}^{k\times n}\)，乘积 \(C=AB\in\mathbb{R}^{m\times n}\) 定义为

\[
C_{ij}=\sum_{l=1}^{k}A_{il}B_{lj}.
\]

规则是 \(A\) 的列数必须等于 \(B\) 的行数，结果取外侧两个维度。它有几种等价的理解方式：按行看，\(C\) 的第 \(i\) 行是 \(A\) 的第 \(i\) 行对 \(B\) 的各行做线性组合；按列看，\(C\) 的第 \(j\) 列是 \(A\) 的各列以 \(B\) 的第 \(j\) 列为系数做线性组合；按元素看，就是 \(A\) 的第 \(i\) 行与 \(B\) 的第 \(j\) 列做点积。矩阵乘法不满足交换律，\(AB\) 与 \(BA\) 往往维度不同，即使维度相同含义也不同。

计算量方面，结果有 \(mn\) 个元素，每个元素需要 \(k\) 次乘法和 \(k-1\) 次加法，因此大约需要 \(2mkn\) 次浮点运算（FLOPs）。这个立方级的规模解释了为什么大矩阵乘法必须交给高度优化的 BLAS 库或 GPU 上的专用 kernel。PyTorch 的 `torch.matmul` 还支持批量矩阵乘法：形状 \((B,m,k)\) 与 \((B,k,n)\) 相乘得到 \((B,m,n)\)，即对 batch 内每个样本独立做一次矩阵乘法；当两个操作数的 rank 不同时，它还会按广播规则扩展维度。

全连接层是最直接的例子。`nn.Linear(d_in, d_out)` 保存形状为 \((d_{\mathrm{out}},d_{\mathrm{in}})\) 的权重 \(W\) 和形状为 \((d_{\mathrm{out}},)\) 的偏置 \(b\)，对形状为 \((\dots,d_{\mathrm{in}})\) 的输入 \(X\) 计算

\[
Y=XW^\top+b,
\]

输出形状为 \((\dots,d_{\mathrm{out}})\)。也就是说，`nn.Linear` 的权重按“输出维在前”存储；写论文公式时很多人习惯写成 \(XW\)，此时 \(W\) 是它的转置。只要在推导和代码之间明确约定，两者不会造成混乱。

## 广播：方便但容易踩坑

广播（broadcasting）允许不同形状的张量逐元素运算。NumPy 与 PyTorch 的规则相同：把两个形状右对齐，从最后一维向左逐维比较；每一对维度要么相等，要么其中一个为 \(1\)，结果维度取较大值。缺失的前导维度视为 \(1\)。

例如，\((B,T,d)\) 与 \((d,)\) 相加，形状 \((d,)\) 被看成 \((1,1,d)\)，偏置因此对每个样本、每个位置共享；\((B,T,d)\) 与表示掩码的 \((T,T)\) 相加，后者被看成 \((1,1,T,T)\)，广播到 \((B,T,T)\) 之类的目标形状。广播省去了显式复制，但它也允许一些语义错误的代码静默通过。典型陷阱有：

- **归约时忘记 `keepdim=True`**。对 \((B,T,d)\) 在序列维上求均值，`x.mean(dim=1)` 的形状是 \((B,d)\)，会自动广播到 \((B,T,d)\)——但它是按最后一维对齐的，要求 \(B\) 与 \(T\) 恰好满足广播条件，否则报错；即使碰巧 \(B=T\)，语义也已经错了。正确写法是 `x.mean(dim=1, keepdim=True)`，得到 \((B,1,d)\)。
- **无意的外积**。\((B,T,1)\) 与 \((B,1,T)\) 相乘会得到 \((B,T,T)\)，如果不小心把某个掩码或标量特征留成了这种形状，显存可能瞬间涨到 \(B T^2\)。
- **原地操作中的广播**。用形状 \((d,)\) 的结果去原地修改 \((B,T,d)\) 之外的张量时要格外小心，形状不匹配的广播可能改变预期。

一个实用的习惯是：在脑海中给每个张量标注形状，对关键步骤写 `assert` 检查形状；PyTorch 的报错通常会给出不可广播的形状，读报错时先看两个形状从右往左对齐。

## einsum：把缩并写成索引

`torch.einsum` 用爱因斯坦求和记号描述张量缩并：输入字符串中重复出现的索引表示对应维度相乘，输出字符串中没有出现的索引表示沿该维求和。例如：

```python
import torch
X = torch.randn(2, 5, 8)   # (B, T, d)
W = torch.randn(8, 16)     # (d, d_out)
K = torch.randn(2, 4, 5, 8)  # (B, H, T, dh)
Q = K

Y = torch.einsum("btd,do->bto", X, W)          # 等价于 X @ W，形状 (2, 5, 16)
S = torch.einsum("bhtd,bhsd->bhts", Q, K)      # 注意力分数，(2, 4, 5, 5)
out = torch.einsum("bhts,bhsd->bhtd", S, K)    # 加权求和，(2, 4, 5, 8)
tr = torch.einsum("ii->", torch.eye(4))        # 迹，结果 scalar
```

einsum 的好处是可读性强：每个维度的角色由字母直接标明，不必反复 `transpose` 再 `matmul`，也就减少了写错转置的机会。对于两个操作数的缩并，它可以看作带标签的批量矩阵乘法，可以先用 `torch.allclose` 验证它和手写 `matmul` 版本等价，再在性能敏感处保留更快的实现。多操作数的复杂缩并可能产生额外中间结果，性能未必最优，应以实测为准。需要注意，同一输入内出现重复索引（如 `"ii->"`）表示取对角元，不同输入之间共享且不在输出中出现的索引才会被求和，索引字母本身没有顺序含义。

## reshape、transpose、stack 与 concat

这几类形状操作经常一起出现，区别在于是否改变元素排列以及是否新增维度：

- `reshape` / `view`：保持元素总数和逻辑顺序不变，把张量重新解释为另一个形状。例如把多头输出 \((B,H,T,d_h)\) 改成 \((B,T,H d_h)\) 之前，需要先 `transpose(1,2)` 变成 \((B,T,H,d_h)\) 并保证内存连续。
- `transpose` / `permute`：交换维度。二维张量用 `transpose(0,1)` 或 `.T`，多维张量用 `permute` 指定新顺序。它们不复制数据，返回的视图可能不连续。
- `stack`：沿新建的维度拼接多个形状相同的张量，结果 rank 加一。例如把 \(L\) 层的输出堆叠成 \((L,B,T,d)\)。
- `cat`：沿已有维度拼接，其余维度必须相同。例如把形状 \((B,T,d_1)\) 与 \((B,T,d_2)\) 在最后一维拼接成 \((B,T,d_1+d_2)\)，或把两段序列沿序列维拼成 \((B,T_1+T_2,d)\)。QKV 融合投影、门控 MLP 中按通道拆分都用 `cat` 与切片完成。

`unsqueeze` 和 `squeeze` 则是插入或删除大小为 \(1\) 的维度，它们常与广播配合使用。

## 实战：追踪一次 Attention 的形状

用一个单头自注意力层把所有规则串起来。设输入 \(X\in\mathbb{R}^{B\times T\times d}\)，投影矩阵 \(W_Q,W_K,W_V,W_O\in\mathbb{R}^{d\times d}\)（这里采用 \(XW\) 的约定，代码中若用 `nn.Linear` 则对应的是权重转置）。第一步计算查询、键、值：

\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad Q,K,V\in\mathbb{R}^{B\times T\times d}.
\]

第二步计算缩放点积分数：

\[
S=\frac{QK^\top}{\sqrt{d_k}}\in\mathbb{R}^{B\times T\times T},
\]

其中转置发生在最后两个维度上，所以 `K.transpose(-2, -1)` 的形状是 \((B,d,T)\)，批量乘法得到每个样本自己的 \(T\times T\) 分数矩阵。第三步加上因果掩码：对每个 query 位置 \(i\) 和 key 位置 \(j\)，若 \(j>i\) 就把分数设为 \(-\infty\)，这样 Softmax 后这些位置的概率为 \(0\)。第四步在最后一维做 Softmax 得到注意力权重 \(A\in\mathbb{R}^{B\times T\times T}\)，每一行之和为 \(1\)。第五步加权求和：

\[
O=AV\in\mathbb{R}^{B\times T\times d},
\]

最后过输出投影 \(OW_O\in\mathbb{R}^{B\times T\times d}\)。层内还可能接入残差、LayerNorm 与前馈网络，其中前馈网络把最后一维从 \(d\) 扩展到 \(4d\) 再压回 \(d\)，每一步也都是矩阵乘法。

多头注意力只是把 \(d\) 拆成 \(H\) 个头，每个头维度 \(d_h=d/H\)。形状流为：投影得到 \((B,T,d)\)，`view` 成 \((B,T,H,d_h)\)，`transpose(1,2)` 成 \((B,H,T,d_h)\)；对每个头独立计算分数得到 \((B,H,T,T)\)，Softmax 在最后一维进行，输出为 \((B,H,T,d_h)\)；再用 `transpose(1,2)` 和 `reshape` 合并回 \((B,T,d)\)，最后过输出投影。下面这段 PyTorch 代码同时验证了单头与多头的形状和等价性：

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, T, d, H = 2, 5, 16, 4
dh = d // H
X = torch.randn(B, T, d)
Wq, Wk, Wv, Wo = (torch.randn(d, d) for _ in range(4))

Q, K, V = X @ Wq, X @ Wk, X @ Wv                # 均为 (B, T, d)
S = Q @ K.transpose(-2, -1) / (d ** 0.5)        # (B, T, T)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
S = S.masked_fill(mask, float("-inf"))          # (T, T) 广播到 (B, T, T)
A = F.softmax(S, dim=-1)                        # 每行只在 j <= i 上归一化
O = A @ V                                       # (B, T, d)
assert torch.allclose(O, torch.einsum("bij,bjd->bid", A, V))
Y = O @ Wo                                      # (B, T, d)

def split_heads(x):                             # (B, T, d) -> (B, H, T, dh)
    return x.view(B, T, H, dh).transpose(1, 2)

Qh, Kh, Vh = map(split_heads, (Q, K, V))        # 均为 (B, H, T, dh)
Sh = torch.einsum("bhtd,bhsd->bhts", Qh, Kh) / (dh ** 0.5)  # (B, H, T, T)
Sh = Sh.masked_fill(mask, float("-inf"))        # (T, T) 广播到 (B, H, T, T)
Ah = F.softmax(Sh, dim=-1)
Oh = torch.einsum("bhts,bhsd->bhtd", Ah, Vh)    # (B, H, T, dh)
Oh = Oh.transpose(1, 2).contiguous().view(B, T, d)          # 合并多头
Yh = Oh @ Wo
assert Yh.shape == (B, T, d)
```

实际实现中还会把缩放点积注意力交给 `F.scaled_dot_product_attention` 之类的融合算子，以节省显存并提高速度；但无论 API 如何封装，内部张量形状的流动就是上面这些。

## 为什么矩阵乘法是 LLM 的主要计算来源

对一个宽度为 \(d\)、层数为 \(L\) 的标准解码器层，注意力部分的四个投影 \(W_Q,W_K,W_V,W_O\) 各有 \(d\times d\) 个参数，共约 \(4d^2\)；前馈网络若把隐藏维扩展到 \(4d\)，两个矩阵合计约 \(8d^2\)。因此每层非嵌入参数约为 \(12d^2\)，\(L\) 层合计约 \(12Ld^2\)，此外还有词表嵌入矩阵带来的 \(Vd\) 级参数。

前向传播的浮点运算量也主要由这些矩阵乘法贡献：一个 token 与某个参数矩阵相乘，所需 FLOPs 约为该矩阵参数量的 \(2\) 倍，因此每 token 的前向计算约为 \(24Ld^2\)；注意力中的 \(QK^\top\) 与 \(AV\) 同样是矩阵乘法，每个 token 每层约 \(4Td\) 次浮点运算，随上下文长度 \(T\) 线性增长（分数矩阵本身随 \(T^2\) 增长）。训练时反向传播的计算量约为前向的两倍，因此训练总计算量常被粗略估计为 \(6ND\)，其中 \(N\) 为非嵌入参数量、\(D\) 为训练 token 数（Hoffmann et al., 2022）。这也解释了工程优化的重点：矩阵乘法可以被映射为 GPU 上的 GEMM，充分利用并行计算单元与低精度 Tensor Core；长上下文时，注意力的 \(T^2\) 项会逐渐变得不可忽略，FlashAttention 等工作正是围绕这一点设计的。关于 GPU 显存、算子融合、并行策略与性能剖析，可继续阅读 [深度学习工程专题](/topics/deep-learning-engineering/)；关于注意力与 Transformer 的结构细节，可阅读 [Transformer 架构专题](/topics/transformer-architecture/) 以及 [梯度下降与反向传播](/posts/llm-fundamentals-gradient-descent-backprop/)。

## 参考资料

1. PyTorch Documentation. *torch.Tensor*. https://pytorch.org/docs/stable/tensors.html
2. PyTorch Documentation. *torch.matmul*. https://pytorch.org/docs/stable/generated/torch.matmul.html
3. PyTorch Documentation. *torch.einsum*. https://pytorch.org/docs/stable/generated/torch.einsum.html
4. NumPy Documentation. *Broadcasting*. https://numpy.org/doc/stable/user/basics.broadcasting.html
5. Vaswani, A., et al. (2017). Attention Is All You Need. arXiv:1706.03762. https://arxiv.org/abs/1706.03762
6. Hoffmann, J., et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556. https://arxiv.org/abs/2203.15556
