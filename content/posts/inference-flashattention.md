---
title: "FlashAttention：IO-Aware 的精确注意力"
date: 2026-12-31T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从标准注意力把 n×n 中间矩阵写入 HBM 的 IO 瓶颈出发，解释 FlashAttention 的分块计算、online softmax 更新、反向重计算与精确性，并讨论 FlashAttention-2/3 及适用边界。"
summary: "FlashAttention 不是近似注意力，而是通过分块和 online softmax 把注意力计算留在 GPU 片上存储中，减少 HBM 读写并避免物化 n×n 矩阵。本文推导其递推更新公式，说明它为什么快、为什么省显存，以及有哪些限制。"
categories: ["Inference & Deployment"]
tags: ["FlashAttention", "注意力", "GPU", "IO-aware"]
series: ["推理与部署"]
weight: 40
ShowToc: true
math: true
---

标准 Self-Attention 的公式只有一行：

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V,
\]

但在 GPU 上，这一行并不是“算完 \(QK^\top\) 就结束”。以 \(Q,K,V\in\mathbb{R}^{n\times d}\) 为例，标准实现会先算出 \(n\times n\) 的分数矩阵 \(S=QK^\top/\sqrt d\)，对它做 softmax 得到 \(P\)，再计算 \(PV\)。这些中间矩阵通常要写入 GPU 的高带宽显存（HBM），attention 的瓶颈往往不是浮点运算次数，而是**在 HBM 与片上 SRAM 之间搬运数据的带宽**。

FlashAttention 的核心洞察是：不把 \(n\times n\) 的矩阵完整写回 HBM，而是把 \(Q,K,V\) 切成小块，在 SRAM/寄存器中完成缩放点积、softmax 归一化与输出累加，并且用 **online softmax** 保证分块结果与完整 softmax 等价。因此它是**精确注意力**（在浮点误差范围内与标准实现一致），不是稀疏化或线性近似。

## 1. 标准注意力的 IO 代价

GPU 有容量大但较慢的 HBM，也有容量小但速度极高的片上 SRAM 与寄存器。注意力中的矩阵乘法本身在算力允许时可以很快完成，但如果每一步都要把 \(S\) 或 \(P\) 写回 HBM 再读出来，时间会被内存带宽拖住。

标准实现的主要 HBM 访问包括：

- 读取 \(Q,K,V\)，共 \(O(nd)\) 个元素；
- 写入并读回 \(S\)（或 softmax 中间量）、\(P\)，共 \(O(n^2)\) 个元素；
- 最终写回输出 \(O(n^2)\) 的读取量在 \(P\) 与 \(V\) 的乘法中还会与 \(n^2\) 相关，但总瓶颈仍是 \(S,P\) 的物化与反复读写。

因此标准注意力的 HBM 访问量可记为 \(\Theta(n^2+nd)\)，额外显存也是 \(O(n^2)\)。以 \(n=4096\)、\(d=64\)、FP16 为例，单个注意力头的 \(S\) 就有 \(4096^2=16{,}777{,}216\) 个元素，约占 32 MiB；若有 32 个头，仅一层的分数矩阵就可达约 1 GiB，这还没有算 \(P\) 和其他层。序列翻倍到 8192，显存会变成四倍。

FlashAttention 的理论分析把 HBM 访问量降到

\[
O\left(\frac{n^2 d^2}{M}\right),
\]

其中 \(M\) 是片上 SRAM 的大小（该式适用于 head 维度相对 SRAM 较小的常见情形）；计算量仍然是 \(O(n^2 d)\)，但中间矩阵不再写入 HBM。它用更少的 IO 换取接近硬件算力上限的实际运行时间，同时在训练中省去了保存 \(n\times n\) 矩阵所需的显存。

## 2. Online Softmax：分块也能得到完整归一化

难点在于 softmax 需要知道整行的最大值和指数和，而分块计算时只能看到一部分列。解决办法是维护每一行的三个统计量：当前最大值 \(m\)、已处理块的指数和 \(l\)、以及加权累加的输出 \(O\)。

设当前已处理完前 \(j-1\) 个 Key/Value 分块，状态为 \((m_i,l_i,O_i)\)。现在到达第 \(j\) 个分块，计算本块的分数

\[
S_{ij}=\frac{Q_i K_j^\top}{\sqrt d}.
\]

先更新这一行的最大值：

\[
m_i^{\text{new}}=\max\left(m_i,\ \operatorname{rowmax}(S_{ij})\right),
\]

再计算修正因子 \(\alpha_i=\exp(m_i-m_i^{\text{new}})\) 与本块的未归一化权重

\[
\tilde{P}_{ij}=\exp\left(S_{ij}-m_i^{\text{new}}\right).
\]

更新归一化分母：

\[
l_i^{\text{new}}=\alpha_i l_i+\operatorname{rowsum}(\tilde{P}_{ij}),
\]

更新输出累加器：

\[
O_i^{\text{new}}=\alpha_i O_i+\tilde{P}_{ij}V_j.
\]

所有块扫描完后，最终输出为

\[
\operatorname{Attention}(Q_i,K,V)=\frac{O_i}{l_i}.
\]

这一递推的正确性来自一个简单事实：给指数同时减去同一个数不会改变比值。每当最大值变大，就把旧的累加量乘以 \(\exp(m_{\text{old}}-m_{\text{new}})\) 重新缩放；旧分母和旧输出都按同一比例缩放，因此最终归一化结果与一次性计算完整 softmax 相同。由于这些状态只在 SRAM/寄存器中更新，\(n\times n\) 的 \(S\) 与 \(P\) 从未被完整物化。

对于因果注意力（Causal Attention），位置 \(i\) 只能看到 \(j\le i\)。分块实现可以跳过完全在右上方的块，只对包含对角线的块施加上三角掩码，因此不会浪费一半计算去算未来位置。

## 3. 前向、反向与重计算

前向阶段，FlashAttention 按 \(Q\) 分块、内层循环遍历 \(K,V\) 分块，使用上面的 online softmax 更新。反向传播时，标准实现通常依赖前向保存的 \(P\) 来计算梯度；FlashAttention 只保存输出 \(O\) 和每行的 log-sum-exp 统计量

\[
\mathrm{LSE}_i=m_i+\log l_i,
\]

然后在反向的每个分块中重新计算 \(S\) 与 \(P\)，再求梯度。这被称为 **recomputation（重计算）**：它增加了一部分前向计算，但避免了存储 \(O(n^2)\) 的注意力矩阵，并减少了反向阶段的 HBM 读写。整体上，重计算的额外 FLOPs 通常远小于省下的内存访问成本，因此在现代 GPU 上反而更快。

## 4. FlashAttention-2 与 FlashAttention-3

FlashAttention 的第一版已经证明了“IO 感知”的价值，但仍然有优化空间。**FlashAttention-2** 主要改进工作划分与并行度：在序列长度维度和 batch/head 维度上更充分地并行，减少非矩阵乘法的运算量，并优化因果掩码下的负载均衡；在 A100 等 GPU 上进一步提升前向与反向速度。

**FlashAttention-3** 面向 NVIDIA Hopper 架构，利用异步执行、TMA（Tensor Memory Accelerator）与 warp specialization 等特性，把矩阵乘法与数据搬运重叠，并研究低精度（如 FP8）下的数值控制。它依然属于精确/可控精度的注意力实现，而不是改变注意力定义的近似模型；具体的精度与硬件支持需要参考对应版本与实验设置。

## 5. 在 PyTorch 中使用

PyTorch 从 2.0 起提供了 `torch.nn.functional.scaled_dot_product_attention`，会根据输入形状、dtype、GPU 架构与可用后端，在 FlashAttention、内存高效注意力（xFormers 风格）和数学实现之间自动选择。下面是一个因果自注意力的调用示例：

```python
import torch
import torch.nn.functional as F

# 形状约定: (batch, num_heads, seq_len, head_dim)
q = torch.randn(2, 8, 1024, 64, device="cuda", dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)

# is_causal=True 会施加因果掩码；具体后端由 PyTorch 自动选择
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(out.shape)  # torch.Size([2, 8, 1024, 64])
```

如果环境中的 PyTorch 没有可用的 FlashAttention 后端，调用仍可能回退到数学实现，因此需要检查实际后端与性能。生产系统也可以直接使用官方 `flash-attention` 库提供的接口，但要注意其支持的 GPU 型号、CUDA 版本、head 维度与 dtype 限制。

## 6. 适用边界与常见误区

第一，FlashAttention **不降低注意力计算的理论复杂度**。它仍然是 \(O(n^2 d)\) 的计算量，只是减少了显存访问和中间显存占用。对超长上下文，若要降低 \(O(n^2)\) 计算，需要的是滑动窗口、稀疏注意力或线性注意力等另一类方法。

第二，它在**训练和 Prefill 阶段**收益通常最大，因为此时序列中有大量 query 可以并行，attention 的矩阵乘法占比较高。到了 Decode 阶段，每个请求每步只有 1 个 query，瓶颈变成读取历史 KV Cache 的带宽，FlashAttention 对单个 token 的加速有限；这时需要 PagedAttention、KV Cache 量化或专门的 decoding kernel。

第三，FlashAttention 依赖特定 GPU 与 kernel 支持。head 维度、数据类型、GPU 架构不满足要求时可能无法使用或性能下降；训练时的反向传播也需要对应实现。不同版本的数值累积顺序可能带来细微的浮点差异，通常不影响收敛，但在严格复现实验时应记录版本与配置。

最后，FlashAttention 常与分块、因果掩码和变长序列（varlen）一起使用；实现时如果错误处理 padding 或 mask，可能得到“看起来正常但语义错误”的结果。使用成熟库并针对边界形状做单元测试，比手写 kernel 更可靠。

## 参考资料

1. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022. arXiv:2205.14135. https://arxiv.org/abs/2205.14135
2. Dao, T. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. 2023. arXiv:2307.08691. https://arxiv.org/abs/2307.08691
3. Shah, J. et al. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. 2024. arXiv:2407.08608. https://arxiv.org/abs/2407.08608
4. Dao-AILab. *flash-attention* 官方仓库. https://github.com/Dao-AILab/flash-attention
5. PyTorch Documentation. *torch.nn.functional.scaled_dot_product_attention*. https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
