---
title: "模型量化：INT8、INT4、GPTQ、AWQ 与 GGUF"
date: 2026-12-31T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 scale/zero-point 的量化基本公式讲起，比较 INT8、INT4、逐通道与分组量化，解释 GPTQ、AWQ、LLM.int8() 和 GGUF 的原理、工具链与精度/显存/速度取舍。"
summary: "量化把模型权重和激活从高精度整数或浮点数映射到更低位宽，是降低显存占用和内存带宽的重要手段。本文给出对称/非对称量化的数学形式，剖析 GPTQ、AWQ、LLM.int8() 与 GGUF 的差异，并说明校准数据、硬件 kernel 和输出质量之间的限制。"
categories: ["Inference & Deployment"]
tags: ["量化", "INT8", "INT4", "GPTQ", "AWQ"]
series: ["推理与部署"]
weight: 30
ShowToc: true
math: true
---

量化（Quantization）是把神经网络中的权重或激活从 FP16、BF16、FP32 映射到更低比特整数（如 INT8、INT4）的过程。对大语言模型来说，它有两个直接收益：模型权重占用更少显存，推理时从内存读取的字节数更少，尤其能缓解 Decode 阶段的内存带宽瓶颈。代价是引入量化误差，并且低位宽 kernel 的可用性、显存布局与硬件支持都会影响真实速度。

本文先建立量化的数学语言，再区分“量化什么”和“怎么量化”，最后讨论几种常见方法。需要特别提醒：**GGUF 是文件格式与推理生态的一部分，不是单一的量化算法**；GPTQ、AWQ 也不是互斥的数学定理，而是不同误差控制与校准策略的实现路线。

## 1. 量化与反量化的基本公式

设原始权重或激活为 \(x\in\mathbb{R}\)，目标位宽为 \(b\)。最常用的线性量化写成

\[
q=\operatorname{clamp}\left(\operatorname{round}\left(\frac{x}{s}\right)+z,\ q_{\min},\ q_{\max}\right),
\]

反量化时恢复近似值

\[
\hat{x}=s\,(q-z),
\]

其中 \(s>0\) 是缩放因子（scale），\(z\) 是零点（zero-point），\(q_{\min},q_{\max}\) 是整数表示范围。对于有符号 8 位整数，通常 \(q\in[-128,127]\)；无符号 8 位整数则取 \([0,255]\)。4 位有符号整数的范围是 \([-8,7]\)。

当 \(z=0\) 时称为**对称量化（symmetric quantization）**，此时量化区间关于 0 对称，通常取

\[
s=\frac{\max_i |x_i|}{2^{b-1}-1},
\]

反量化简化为 \(\hat{x}=s q\)。对称量化的实现简单，且零值能精确表示；但对于分布明显偏移且没有零点的数据（例如某些激活），会浪费一半的动态范围。**非对称量化（asymmetric quantization）** 保留零点，先根据 \(\min x\) 与 \(\max x\) 计算

\[
s=\frac{\max x-\min x}{q_{\max}-q_{\min}},
\qquad
z=\operatorname{round}\left(q_{\min}-\frac{\min x}{s}\right),
\]

再用 \(\hat{x}=s(q-z)\) 恢复。它更适合非对称分布的激活或权重，但需要额外保存零点，kernel 也要处理零点偏移。

量化的粒度同样重要：**per-tensor** 对整个张量共用一组 \(s,z\)；**per-channel** 对每个输出通道（权重矩阵的一行或一列）分别量化；**per-group** 把通道内再按固定组大小（如 32、64、128 个元素）分组，每组独立计算缩放因子。粒度越细，离群值对同组其他值的影响越小，精度通常越好，但元数据开销和反量化指令也越多。

## 2. INT8、INT4 与显存收益

以 \(N\) 个参数的模型为例，忽略嵌入层与输出层不量化的部分，只估算权重本身的存储：

\[
M_{\text{weight}} \approx \frac{N\cdot b}{8}\ \text{bytes}.
\]

对一个 7B 参数的模型，FP16 权重约 14 GB，INT8 约 7 GB，INT4 约 3.5 GB。实际使用分组量化时还要加上 scale（有时还有 zero-point）占用：例如每组 128 个权重配一个 FP16 scale，平均每权重额外 \(16/128=0.125\) bit；若再加 FP16 zero-point，则再加 \(0.125\) bit。对于 7B 模型，4-bit 权重加上这些元数据约为 3.6–3.8 GB，而不是精确的 3.5 GB。

INT8 通常作为较稳妥的量化方案：权重和激活都可以 8 位存储，精度损失相对可控；但激活中存在少量幅度很大的离群通道（outlier channels），直接 per-tensor INT8 会拉大 scale，导致其他通道的量化分辨率变差。**LLM.int8()** 的做法是把矩阵乘法中的离群特征维度拆分出来，用 FP16 计算，其余部分用 INT8 的向量级量化；这样既保留 8 位矩阵乘法的收益，又避免离群值污染整体精度。

INT4 把权重压缩得更小，但只能表示 16 个离散值，误差明显更大，通常只量化权重，激活保持 FP16/BF16（即 W4A16）。这时推理的收益主要来自减少权重读取带宽；在 GPU 上还需要高效的 dequantize + GEMV/GEMM kernel，否则解量化指令可能抵消带宽节省。常见方法有 GPTQ 和 AWQ，它们都在“如何选择 scale 和如何补偿误差”上做文章。

## 3. 训练后量化与量化感知训练

**PTQ（Post-Training Quantization，训练后量化）** 在模型训练完成后，用少量校准数据（calibration data）统计激活范围或求解重构误差，把权重转成低精度，不需要重新训练完整模型。GPTQ、AWQ 以及大多数 INT8/INT4 权重压缩都属于 PTQ 范畴。PTQ 成本低，适合已经训练好的开源模型，但精度取决于校准数据是否代表实际分布，也可能在特定任务上出现明显退化。

**QAT（Quantization-Aware Training，量化感知训练）** 则在训练或微调阶段模拟量化误差，通常使用直通估计器（straight-through estimator）把舍入的梯度近似传回去，让模型权重主动适应低精度表示。QAT 可能得到更好的低比特精度，但需要训练资源和数据，通常用于对精度要求高、同时愿意付出再训练成本的场景。另外，量化后往往需要校准集上的一致性检查，而不是只看困惑度一个数字。

## 4. GPTQ：逐层二阶误差补偿

GPTQ 把权重量化看作逐层的重构问题：给定该层输入 \(X\)，希望量化权重 \(\hat{W}\) 尽量保持输出接近原来的 \(WX\)。对一层线性层，目标可以写成

\[
\arg\min_{\hat{W}} \left\| W X - \hat{W} X \right\|_2^2.
\]

当按列逐个量化权重时，可以把当前列量化造成的误差分摊到尚未量化的列上。GPTQ 使用层输出的近似二阶信息（Hessian 近似为 \(H=2XX^\top\)，实际实现中还会加入阻尼项保证数值稳定），并利用逆 Hessian 的对角元素估计每一列的量化敏感度；在量化某一列后，用剩余列补偿误差。其思想上承 OBQ（Optimal Brain Quantization），但通过固定量化顺序、批量更新和 Cholesky 分解把成本降到可在数十亿参数模型上运行。

GPTQ 的典型配置包括 4-bit 权重、group size 128、是否启用 act-order（按激活敏感度调整列顺序）等。它是一类**逐层误差补偿**的方法：实现相对成熟，GPU 上也有对应 kernel（如 GPTQ 配套的推理库、ExLlama 等），但需要校准数据，对极端离群值仍可能敏感；不同模型、不同 group size 下的精度差异需要通过实际评测确认。

## 5. AWQ：激活感知的权重量化

AWQ（Activation-aware Weight Quantization）观察到，权重的量化敏感度并不只由权重本身决定：与**幅度较大的激活通道**相连的权重更重要。只按权重大小保护少数显著权重并不是最优的，因为权重的重要性还取决于它乘以的激活有多大。

AWQ 的做法是在量化前对权重做逐通道缩放，等价于在计算图中把一部分动态范围从权重转移给激活：

\[
Y = XW = (X/\alpha)\,(W\cdot\alpha),
\]

其中 \(\alpha\) 是按激活幅度搜索得到的通道缩放因子。通过搜索或经验规则选择 \(\alpha\)，让显著通道的权重在量化后保留更高精度，同时不引入额外矩阵乘。AWQ 通常用于 W4A16（4 位权重、16 位激活）的权重量化，强调在保持高效推理 kernel 的同时改善精度。与 GPTQ 相比，AWQ 不以逐层二阶误差补偿为核心，而是利用激活统计信息做缩放保护；两者都属于 PTQ 权重量化，实际选择应看模型、硬件与工具链支持。

## 6. GGUF 与推理生态

**GGUF（GPT-Generated Unified Format）** 是 llama.cpp 生态使用的单文件模型格式，用来保存模型元数据、张量数据和量化类型。它最初用于替代 GGML 旧格式，支持 CPU 与多种 GPU 后端，也便于把量化后的权重分发为单个文件。GGUF 本身解决的是“如何组织和加载权重”，具体张量可以采用不同的量化方案，例如 8-bit、4-bit、5-bit 以及 K-quants 系列。

常见的文件名后缀如 `Q4_K_M` 表示采用 K-quants 的 4 位量化、并在不同张量上使用混合位宽（M 通常代表 medium 档位）；`Q5_K_M`、`Q8_0` 等则是其他位宽或块格式。不同档位在显存占用、速度和输出质量之间取舍，具体定义应以 llama.cpp 当前版本与官方文档为准，不能把某个后缀当作跨所有工具的通用标准。GGUF 文件可以高效加载，但推理速度仍取决于后端、量化 kernel、CPU 指令集、GPU 卸载层数与内存带宽。

另一个容易混淆的概念是“量化格式”与“量化算法”：GPTQ、AWQ 是确定权重数值的方法；GGUF 是承载结果的文件格式；`llama.cpp`、vLLM、TensorRT-LLM 等推理引擎则决定如何执行这些权重。同一种 4-bit 方法在不同引擎中的实际速度可能差别很大。

## 7. 代码：一个最小对称量化示例

下面的 PyTorch 代码演示按输出通道的对称 4-bit 权重量化与反量化，便于观察 scale、舍入和误差：

```python
import torch

def quantize_per_channel_sym(w: torch.Tensor, bits: int = 4):
    # w: (out_features, in_features)
    qmax = 2 ** (bits - 1) - 1          # 4-bit -> 7, 8-bit -> 127
    qmin = -qmax - 1                    # 4-bit -> -8, 8-bit -> -128
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(w / scale), qmin, qmax).to(torch.int8)
    return q, scale

def dequantize_sym(q: torch.Tensor, scale: torch.Tensor):
    return q.to(scale.dtype) * scale

w = torch.randn(64, 128)
q, scale = quantize_per_channel_sym(w, bits=4)
w_hat = dequantize_sym(q, scale)
print("max abs error:", (w - w_hat).abs().max().item())
```

这段代码只用于理解量化公式。实际 GPTQ/AWQ 还会处理分组、误差补偿、激活离群值、校准数据与融合 kernel；在生产环境应使用经过验证的库，而不是直接手写量化器。

## 8. 量化方案对比与局限

| 方案 | 量化对象 | 主要思想 | 典型收益 | 主要风险 |
| --- | --- | --- | --- | --- |
| LLM.int8() | 权重与激活 | 离群维度用 FP16，其余 INT8 | 显存减半、精度较稳 | 实现复杂，速度依赖 kernel |
| GPTQ | 权重（W4A16 等） | 逐层二阶误差补偿 | 4-bit 权重、GPU 推理成熟 | 需校准数据，层敏感度差异 |
| AWQ | 权重（W4A16） | 激活感知的逐通道缩放 | 保护显著通道、效率较高 | 仍需校准与合适 kernel |
| GGUF / llama.cpp | 权重文件 | 单文件格式 + 多种块量化 | 端侧/CPU 部署方便 | 不是算法标准，质量看具体档位 |

量化不是“比特越低越好”。低位宽可能损害长上下文、数学推理、代码生成和多语言能力，而且困惑度变化不一定能完全反映这些任务的退化。选型时至少要检查：目标硬件是否有高效 kernel、量化后显存是否真的下降、预填充（compute-bound）与解码（memory-bound）的速度分别如何、以及在代表性任务上的质量差异。若模型本身较小或对精度极敏感，INT8 或仅量化部分层可能比激进 INT4 更合适。

## 参考资料

1. Jacob, B. et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR 2018. arXiv:1712.05877. https://arxiv.org/abs/1712.05877
2. Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022. arXiv:2208.07339. https://arxiv.org/abs/2208.07339
3. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR 2023. arXiv:2210.17323. https://arxiv.org/abs/2210.17323
4. Lin, J. et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*. MLSys 2024. arXiv:2306.00978. https://arxiv.org/abs/2306.00978
5. llama.cpp 官方仓库与 GGUF 文档. https://github.com/ggml-org/llama.cpp
