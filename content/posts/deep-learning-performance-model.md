---
title: "FLOPs、Memory Bandwidth、吞吐与参数量计算"
date: 2026-12-30T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 FLOPs、算术强度与 Roofline 出发，建立 Transformer 参数量、训练与推理计算量、显存占用和吞吐指标的统一估算方法。"
summary: "厘清 FLOPs/FMA/MAC、Memory Bandwidth、Roofline、训练与推理吞吐和 MFU，并推导 Transformer 参数量、6ND 训练计算量、2N 推理计算量与显存估算，配合 7B/70B 数值例子。"
categories: ["Deep Learning & Engineering"]
tags: ["FLOPs", "Roofline", "吞吐", "参数量", "显存带宽"]
series: ["深度学习与工程"]
weight: 40
ShowToc: true
math: true
---

评价一个模型或一次训练任务，常听到几个数字：70B 参数、每 token 2N FLOPs、训练需要 6ND FLOPs、GPU 峰值几百 TFLOP/s、显存带宽几 TB/s、MFU 百分之几十。它们分别描述容量、计算量、计算速度和数据搬运速度，不能混用。本文属于[深度学习与工程](/topics/deep-learning-engineering/)专题，给出一套可手算的估算框架，并说明每个近似背后的假设。

## 1. FLOPs、FMA 与 MAC

**FMA**（fused multiply-add）执行 \(a\times b+c\)：一次乘法和一次加法融合成一条指令。按“乘法算一次、加法算一次”的约定，1 次 FMA 等于 2 FLOPs；**MAC**（multiply-accumulate）通常也指一次乘加，等于 2 FLOPs。不过文献和工具并不总是统一：有的把 MAC 当作 1 个操作计数，有的在稀疏/稠密、是否含累加上写得含糊，引用数字时必须确认约定，否则可能相差两倍。通常用“FLOPs”表示浮点运算次数，用“FLOP/s”表示每秒浮点运算次数（速度）。

例如矩阵乘法 \(C=AB\)，\(A\in\mathbb{R}^{M\times K}\)，\(B\in\mathbb{R}^{K\times N}\)，计算 \(C\) 需要 \(MNK\) 次乘加，即

\[
\text{FLOPs}(AB)=2MNK.
\]

这个公式适用于线性层、注意力投影等由矩阵乘法主导的算子，是后文所有估算的基础。

## 2. Memory Bandwidth、算术强度与 Roofline

GPU 的峰值算力和显存带宽往往不匹配。记峰值计算吞吐为 \(P_{\text{peak}}\)（FLOP/s），HBM 带宽为 \(B_{\text{mem}}\)（byte/s），一个算子从 HBM 搬运 \(Q\) 字节完成 \(F\) 次浮点运算，则**算术强度**定义为

\[
I=\frac{F}{Q}\quad(\text{FLOP/byte}).
\]

Roofline 模型把性能上限近似为

\[
P_{\text{ceil}}=\min\left(P_{\text{peak}},\ I\times B_{\text{mem}}\right).
\]

两条屋顶的交点称为脊点

\[
I_{\text{ridge}}=\frac{P_{\text{peak}}}{B_{\text{mem}}}.
\]

若 \(I<I_{\text{ridge}}\)，算子受显存带宽限制（memory-bound），即使算力空闲也快不起来；若 \(I>I_{\text{ridge}}\)，则受计算限制（compute-bound），应关注算力利用率。例如假设某 GPU 的 \(P_{\text{peak}}=300\ \text{TFLOP/s}\)、\(B_{\text{mem}}=3\ \text{TB/s}\)，脊点为 100 FLOP/byte；一个算术强度只有 20 FLOP/byte 的 kernel，理论性能上限约为 60 TFLOP/s。实际硬件的峰值算力与带宽应以 NVIDIA 官方文档中的规格为准。注意这里的 \(Q\) 应按实际 HBM 流量统计，片上缓存命中会降低外部流量、提高有效算术强度；Roofline 只给上界，不包含延迟、并行度和 kernel 启动开销。

## 3. Transformer 参数量：从公式到 7B/70B

考虑一个仅解码器的 Transformer，记层数为 \(L\)、隐藏维度为 \(d\)、FFN 中间维度为 \(d_{\text{ff}}\)、词表大小为 \(V\)。先按标准多头注意力（MHA）、两层 FFN、无偏置的简化结构计算每层参数量：

- 注意力有 Q、K、V、O 四个投影，每个都是 \(d\times d\)，共 \(4d^2\) 个参数；
- 两层 FFN，若中间维度为 \(4d\)，参数量为 \(d\cdot4d+4d\cdot d=8d^2\)；
- 每层的 LayerNorm 或 RMSNorm 只有 \(O(d)\) 个参数，相比 \(d^2\) 可先忽略。

因此每层约 \(12d^2\)，再乘层数并加上词嵌入与输出头：

\[
N \approx 12Ld^2 + Vd\left(1+\mathbf{1}_{\text{untied}}\right),
\]

其中 \(\mathbf{1}_{\text{untied}}\) 在输入嵌入与 LM head 不共享权重时为 1，共享时为 0。层归一化、偏置等低阶项可最后补上。

**但 \(12Ld^2\) 只是一个基准系数**。如果使用 SwiGLU，FFN 有 gate、up、down 三个矩阵，参数量变成 \(3d\,d_{\text{ff}}\)；当 \(d_{\text{ff}}=4d\) 时 FFN 为 \(12d^2\)，总系数变为 \(4+12=16\)。为了控制参数，常见模型会把 \(d_{\text{ff}}\) 缩小到约 \(\frac{8}{3}d\)，使 FFN 回到约 \(8d^2\)，总系数接近 12。若使用 GQA，K、V 的头数少于 Q 的头数，注意力参数也会小于 \(4d^2\)。因此看到 7B/70B 标签时，最好回到实际配置逐项核对。

| 模型配置（Llama 2 风格，无偏置、SwiGLU、RMSNorm） | 层数 L | d | d_ff | 注意力/层 | FFN/层 | 估算参数量 |
|---|---:|---:|---:|---:|---:|---:|
| 7B（MHA，32 头） | 32 | 4096 | 11008 | \(4d^2\) | \(3d\cdot d_{\text{ff}}\) | 约 6.74B |
| 70B（GQA，64 Q 头/8 KV 头） | 80 | 8192 | 28672 | \(2d^2+2d\cdot(d/8)=2.25d^2\) | \(3d\cdot d_{\text{ff}}\) | 约 68.98B |

表中已计入不共享的输入嵌入与 LM head（各 \(Vd\)，\(V=32000\)）以及 RMSNorm。7B 的每层约为 \(4d^2+8.0625d^2=12.0625d^2\)；70B 的 \(d_{\text{ff}}=3.5d\)，FFN 为 \(10.5d^2\)，加上 GQA 的 \(2.25d^2\) 得每层 \(12.75d^2\)，所以两者都接近但不严格等于 \(12Ld^2\)。

下面的函数按上述结构直接计算参数量，`n_heads` 和 `n_kv_heads` 决定 GQA，`tied` 控制是否共享嵌入和 LM head：

```python
def llama_params(L, d, n_heads, n_kv_heads, d_ff, V, tied=False):
    d_head = d // n_heads
    attn = 2 * d * d + 2 * d * (n_kv_heads * d_head)  # Q、O 各 d*d，K、V 各 d*d_kv
    ffn = 3 * d * d_ff                              # SwiGLU: gate、up、down
    emb = V * d * (1 if tied else 2)                # 输入嵌入，可选 LM head
    return L * (attn + ffn + 2 * d) + d + emb       # 每层 2 个 RMSNorm，另有末尾 norm

print(llama_params(32, 4096, 32, 32, 11008, 32000) / 1e9)  # 约 6.74
print(llama_params(80, 8192, 64, 8, 28672, 32000) / 1e9)   # 约 68.98
```

## 4. 训练 FLOPs：为什么是 6ND

设模型参数量为 \(N\)，训练语料共 \(D\) 个 token。一次前向传播对每个参数大约做一次乘加，按 2 FLOPs 计，前向约 \(2ND\)；反向传播需要计算对输入的梯度和对参数的梯度，计算量通常约为前向的两倍，即 \(4ND\)。因此训练总计算量的常用近似为

\[
C_{\text{train}} \approx 2ND + 4ND = 6ND.
\]

这里 \(D\) 是整个训练过程处理过的 token 总数，不是序列长度；若每步处理 \(D_{\text{step}}\) 个 token，则单步约 \(6ND_{\text{step}}\) FLOPs。这个近似把矩阵乘法当作绝对主体，忽略了注意力分数矩阵的二次项、激活函数、softmax、优化器更新、梯度检查点重算以及通信；序列很长、模型很小、重算很多或混合专家（MoE）只激活部分参数时，都需要修正。

例如 \(N=7\times10^9\)、\(D=10^{12}\)，则 \(C_{\text{train}}\approx6\times7\times10^9\times10^{12}=4.2\times10^{22}\) FLOPs。若使用 1024 张假设峰值 300 TFLOP/s 的 GPU，并假定实际达到峰值 40% 的持续算力，则总算力为 \(1024\times300\times10^{12}\times0.4\approx1.23\times10^{17}\) FLOP/s，训练时间大约为 \(4.2\times10^{22}/1.23\times10^{17}\approx3.4\times10^5\) s，约 4 天。这个估算忽略了通信和扩展效率，只用来建立数量级直觉。Kaplan 等人的语言模型缩放律把损失与参数量、数据量和计算量联系起来，强调计算预算要与模型规模、训练 token 数共同规划，而不是只追求参数量。

## 5. 训练与推理吞吐、MFU

**Training Throughput** 通常用每秒处理的样本数或 token 数表示。若全局批大小对应 \(D_{\text{step}}\) 个 token、一步耗时 \(t_{\text{step}}\)，则全局吞吐为 \(D_{\text{step}}/t_{\text{step}}\) tokens/s，除以并行 GPU 数得到每卡吞吐。报告时要说明是否把 padding token 算在内、是否包含梯度累积的多个 micro-batch，以及序列长度。Megatron-LM 等系统工作表明，当模型大到单卡放不下时，需要用张量并行等方式切分计算和状态，吞吐数字只有连同并行配置与通信开销才有意义。

**Inference Throughput** 常用每秒生成的输出 token 数衡量，也可统计包含 prompt 在内的总 token 数；它和单请求延迟（首 token 延迟 TTFT、每输出 token 延迟 TPOT）不是一回事。增大 batch 或采用连续批处理通常能提高吞吐，但可能抬高单请求延迟，服务系统需要在这两者之间取舍。

**MFU**（Model FLOPs Utilization）衡量实际训练速度距离硬件峰值的比例：

\[
\text{MFU}=\frac{C_{\text{model}}}{N_{\text{GPU}}\cdot P_{\text{peak}}\cdot t},
\]

其中 \(C_{\text{model}}\) 通常按 \(6ND_{\text{step}}\) 计算模型本身的前向/反向 FLOPs，不含重计算、通信和优化器额外开销；若把重计算等所有硬件执行的 FLOPs 都算进来，得到的指标常称为 HFU。MFU 这一指标在 PaLM 等大模型训练报告中被广泛使用。MFU 低不一定是代码写得差，它可能受显存带宽、通信、流水线气泡、批次过小或 kernel 效率限制；MFU 也不能仅凭公式和峰值推出，需要实测步时。举例来说，若某步处理 \(4\times10^6\) 个 token、耗时 2 s、使用 1024 张峰值 300 TFLOP/s 的 GPU，则 \(C_{\text{model}}\approx6\times7\times10^9\times4\times10^6=1.68\times10^{17}\) FLOPs，MFU 约为 \(1.68\times10^{17}/(1024\times3\times10^{14}\times2)\approx27\%\)。这些都是示意假设，不代表任何实际系统的基准成绩。

## 6. 推理 FLOPs、prefill 与 decode

推理时没有反向传播，生成一个 token 的前向计算量约为

\[
C_{\text{decode/token}} \approx 2N,
\]

这是权重矩阵乘法的乘加计数；对长度为 \(T\) 的 prompt 做 prefill，计算量约为 \(2NT\)，另外还有注意力分数随 \(T^2\) 增长的部分。对 7B 模型，每生成一个 token 约需 \(1.4\times10^{10}\) FLOPs。

但 FLOPs 不是全部。计算 \(2N\) 需要读取约 \(N\) 个参数；若权重用 BF16 存储（每参数 2 字节），单请求 decode 时算术强度约为

\[
I_{\text{decode}}\approx\frac{2N}{2N}=1\ \text{FLOP/byte},
\]

远低于典型 GPU 的脊点，因此 **decode 通常受显存带宽限制**。若 batch 中有 \(B\) 个请求同时 decode，权重读取可被 \(B\) 个 token 分摊，算术强度近似提高到 \(B\) FLOP/byte，较大的 batch 才可能把 decode 推向计算受限；同时每个请求的 KV Cache 都要读取，会增加额外流量。相比之下，prefill 一次并行处理 \(T\) 个 prompt token，权重读取被 \(T\) 个 token 分摊，算术强度约为 \(T\) FLOP/byte（忽略注意力和其他访存），所以长 prompt 的 prefill 通常是计算受限，decode 才是很多推理服务的带宽瓶颈。

以 7B、BF16 权重为例，权重约占 14 GB；若 GPU 的 HBM 带宽为 3 TB/s，则单请求 decode 仅“读一遍权重”的理论下限就是 \(14\ \text{GB}/3\ \text{TB/s}\approx4.7\) ms/token，对应约 210 token/s 的上界。实际还要读 KV Cache、写激活并受 kernel 启动和调度影响，吞吐通常低于这个理想值；这个数字也解释了为什么量化权重、增大并行 batch 和优化 KV Cache 对推理如此重要。

## 7. 显存估算与限制

推理显存至少包括权重、KV Cache 和激活/临时缓冲。权重显存为 \(N\times b_{\text{weight}}\)：7B 的 BF16 权重约 14 GB，70B 约 140 GB，后者单张 80 GB GPU 放不下，需要多卡切分或量化。KV Cache 与批量、上下文长度成正比，具体公式已在 [GPU 架构、CUDA 基础与显存](/posts/deep-learning-gpu-cuda/)中给出。训练显存还要加上梯度、优化器状态和保存的激活，通常远大于推理。

这些估算的价值在于快速排除不可行方案：先判断任务是算力受限还是带宽受限，再决定优化方向。若一个算子算术强度低，优先考虑融合 kernel、提高数据复用、量化或增加 batch；若已经 compute-bound，则关注 Tensor Core 利用率、并行策略和通信重叠。Roofline、\(6ND\) 和 \(2N\) 都是先验估计，最终仍要以实际 profile 为准。

## 参考资料

1. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., Amodei, D. *Scaling Laws for Neural Language Models*. 2020. arXiv:2001.08361. https://arxiv.org/abs/2001.08361
2. Williams, S., Waterman, A., Patterson, D. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4):65–76, 2009. https://doi.org/10.1145/1498765.1498785
3. Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., Catanzaro, B. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. 2019. arXiv:1909.08053. https://arxiv.org/abs/1909.08053
4. NVIDIA. *CUDA C++ Best Practices Guide*. NVIDIA Developer Documentation, 2026. https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
5. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. *Attention Is All You Need*. NeurIPS, 2017. arXiv:1706.03762. https://arxiv.org/abs/1706.03762
6. Chowdhery, A., Narang, S., Devlin, J., Bosma, M., Mishra, G., Roberts, A., et al. *PaLM: Scaling Language Modeling with Pathways*. 2022. arXiv:2204.02311. https://arxiv.org/abs/2204.02311
