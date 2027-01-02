---
title: "GPU 架构、CUDA 基础与显存"
date: 2026-12-29T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 SM、warp 与 CUDA 线程模型出发，理解 GPU 存储层级、CUDA 编程基础、矩阵乘 tiling，以及模型训练和推理的显存占用构成。"
summary: "梳理 GPU 的 SM、warp、SIMT 与 Tensor Core，讲清 CUDA kernel、线程索引和 shared memory，分析显存层级、带宽瓶颈，并给出 7B 模型显存占用的粗略估算。"
categories: ["Deep Learning & Engineering"]
tags: ["GPU", "CUDA", "显存", "Tensor Core"]
series: ["深度学习与工程"]
weight: 30
ShowToc: true
math: true
---

CPU 擅长低延迟的串行控制，GPU 则把大量计算资源用于吞吐：同一时刻有成千上万个线程执行相似的操作，用足够多的并行工作掩盖内存访问和指令延迟。深度学习中的矩阵乘法、卷积和归一化都包含大量独立元素，因此能把 GPU 的计算单元喂饱。本文属于[深度学习与工程](/topics/deep-learning-engineering/)专题，先看硬件组织方式，再看 CUDA 如何把线程映射到硬件，最后计算显存占用。

## 1. GPU Architecture：从 SM 到 warp

现代 NVIDIA GPU 的计算核心是流多处理器（Streaming Multiprocessor，SM）。一张 GPU 有多个 SM；每个 SM 内部有若干 warp 调度器、寄存器文件、共享内存/L1 缓存，以及执行算术运算的 CUDA Core 和负责矩阵乘加的 Tensor Core。不同架构的 SM 数量、寄存器容量和缓存比例不同，但编程模型基本一致。

CUDA 把并行工作组织成三级：

- **thread**：最小的执行单位；
- **warp**：32 个连续线程组成的调度单位（NVIDIA GPU 上固定为 32），warp 内的线程执行同一条指令；
- **block / grid**：block 是线程块，可包含多个 warp，被整体调度到一个 SM 上；grid 是一次 kernel 启动的所有 block 集合。

这种执行模型称为 SIMT（Single Instruction, Multiple Threads）。同一 warp 的线程各有寄存器和程序计数器，但遇到条件分支时，如果不同线程走向不同路径，硬件会串行执行各分支并屏蔽不参与的线程，这就是 warp divergence。因此，应尽量让同一 warp 内的线程走相同控制流，并保证访存连续。

SM 的占用率（occupancy）表示一个 SM 上活跃 warp 数与硬件上限的比值，受每线程寄存器数、每 block 共享内存和线程数限制。占用率高不一定最快，但它提供了更多可切换的 warp 来隐藏 HBM 的长延迟。

**Tensor Core** 是专门加速矩阵乘加的硬件单元，从 Volta 架构开始引入，用一条指令完成小矩阵块（不同代际支持的形状不同，例如 Ampere 上常见的 `m16n8k16` FP16 MMA）的乘加，再把结果累加到累加器。它大幅提高了半精度、TF32 等低精度矩阵运算的峰值吞吐，但要求矩阵尺寸、内存对齐和数据布局合适；如果形状不匹配，框架会回退到普通 CUDA Core 路径。

## 2. CUDA Basics：kernel、线程索引与内存

CUDA 程序分为运行在 CPU 上的 host 代码和运行在 GPU 上的 device 代码。`__global__` 标记的函数称为 kernel，由 host 用 `kernel<<<gridDim, blockDim>>>(args...)` 启动；每个线程通过 `blockIdx`、`threadIdx` 和 `blockDim` 计算自己的全局索引。下面是最直接的向量加法：

```cuda
__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
// host 侧：vec_add<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n);
```

host 与 device 有各自的内存空间：普通 `cudaMalloc` 分配的显存不能由 CPU 直接解引用，需要 `cudaMemcpy` 在 host 和 device 之间复制；也可以用 `cudaMallocManaged` 做统一内存，或使用框架封装的异步拷贝与流。设备端通过 `cudaDeviceSynchronize()` 或流、事件同步来等待 kernel 完成；实际训练中这些拷贝和同步通常由 PyTorch 等框架管理，但理解它们有助于排查性能问题。

**矩阵乘法的 tiling** 是 CUDA 优化的典型案例。设 \(C=AB\)，\(A\in\mathbb{R}^{M\times K}\)，\(B\in\mathbb{R}^{K\times N}\)。每个线程若直接从 HBM 读取一行和一列做点积，同一个元素会被大量线程反复加载。Tiling 让一个 block 负责输出矩阵中 \(T\times T\) 的小块：block 沿 \(K\) 维分块循环，每次协作把 A 的一块和 B 的一块加载到共享内存，同步后让块内每个线程从共享内存累积乘加，再同步进入下一块。这样全局内存的重复读取显著减少，算术强度提高。下面是一个固定 \(16\times16\) tile 的示意 kernel（假设矩阵按行主序、尺寸任意）：

```cuda
#define TILE 16

__global__ void matmul_tiled(const float* A, const float* B, float* C,
                             int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        if (row < M && k0 + threadIdx.x < K)
            As[threadIdx.y][threadIdx.x] = A[row * K + k0 + threadIdx.x];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;
        if (k0 + threadIdx.y < K && col < N)
            Bs[threadIdx.y][threadIdx.x] = B[(k0 + threadIdx.y) * N + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
// 启动：grid=dim3((N + 15) / 16, (M + 15) / 16)，block=dim3(16, 16)
```

这里两次 `__syncthreads()` 分别保证写入后的 tile 可读，以及所有线程读完当前 tile 后再覆盖共享内存。实际高性能库（如 cuBLAS）会进一步使用寄存器分块、双缓冲、向量化访存和 Tensor Core，原理仍是尽量让每个字节从 HBM 搬运后复用更多次。

## 3. GPU Memory 层级与带宽

GPU 存储层级可以按“离计算单元由近到远”理解：

- **寄存器**：每个线程私有，访问最快、延迟最低；用量过大会降低可同时驻留的 warp 数。
- **共享内存**：每个 block 内线程共享，由程序员显式管理，容量小但带宽高；适合保存 tile、归约中间结果，需注意 bank conflict。
- **L1/L2 缓存**：L1 通常与共享内存共享硬件资源，L2 由整个 GPU 共享，缓存对不规则的全局访存和跨 SM 数据交换很重要。
- **HBM（全局显存）**：容量大（数十 GB），带宽高但延迟远高于片上存储。例如 NVIDIA 公开规格中 A100 SXM 的 HBM 带宽约为 2.0 TB/s，H100 SXM 约为 3.35 TB/s。

带宽指单位时间能传输多少字节，而不是多少 FLOPs。一个 kernel 如果每从 HBM 读一个字节只做很少的算术，就会卡在显存带宽上；反之，若数据在寄存器或共享内存中被复用很多次，才可能接近计算峰值。这个判断将在[性能模型文章](/posts/deep-learning-performance-model/)中用 Roofline 定量化。

## 4. 显存占用构成：以 7B 模型为例

训练一个稠密模型时，显存不仅存权重，通常还包括：

1. **模型权重**：\(P\times b_{\text{weight}}\) 字节；
2. **梯度**：与权重同形，通常同样大小；
3. **优化器状态**：SGD 加动量需要一个同形缓冲区；Adam/AdamW 需要一阶、二阶矩两个状态；
4. **激活值与临时缓冲**：前向保存下来供反向使用的中间张量，大小随批大小、序列长度、层数和实现变化，常是 OOM 的主因。

以混合精度 Adam 训练 \(P=7\times10^9\) 参数的模型为例，并作如下假设：权重和梯度用 2 字节的 FP16/BF16，另存 4 字节 FP32 主权重，Adam 的两个状态各 4 字节，不计激活、通信缓冲和框架开销。则仅权重、梯度与优化器状态约为

\[
7\times10^9\times(2+2+4+4+4)\ \text{字节}=112\ \text{GB}
\]

（按十进制 GB 计；若用 FP32 权重和梯度搭配 Adam，同样约为每参数 16 字节）。这个数字已经超过单张 80 GB GPU；实际训练必须借助 ZeRO/FSDP 等分片、梯度检查点（用重算换显存）或降低优化器状态精度。注意，以上没有计算激活值，因此真实占用更高。

推理阶段不需要梯度和优化器状态，7B 模型用 BF16 权重约占 14 GB；但还要为 KV Cache 留空间。对 Transformer，每个 token 的 KV Cache 大小为

\[
2\times L\times n_{\text{kv}}\times d_{\text{head}}\times b_{\text{kv}}\ \text{字节},
\]

其中 2 对应 K 和 V，\(L\) 是层数，\(n_{\text{kv}}\) 是 KV 头数，\(d_{\text{head}}\) 是每头维度。以 7B、L=32、32 个 KV 头、每头 128 维、BF16 为例，每 token 约 0.5 MiB，4096 个 token 就需要约 2 GiB；批量越大、上下文越长，KV Cache 越可观。

## 5. 为什么会 OOM

显存溢出的常见原因可以归为几类：批量或序列过长导致激活值暴涨；优化器状态和主权重在 7B 以上模型中占比过高；推理时没有关闭梯度、忘记 `torch.no_grad()` 或保留了带计算图的中间结果；一次性生成巨大的 logits 张量或拼接长序列；缓存碎片和临时缓冲区叠加。排查时先看权重、梯度、优化器状态、激活与 KV Cache 各占多少，再决定是减 batch、开梯度检查点、分片参数，还是优化实现。

显存容量决定“能不能放下”，HBM 带宽决定“数据搬得快不快”。后者如何量化成算术强度和 Roofline 上限，见[FLOPs、Memory Bandwidth、吞吐与参数量计算](/posts/deep-learning-performance-model/)。

## 参考资料

1. NVIDIA. *CUDA C++ Programming Guide*. NVIDIA Developer Documentation, 2026. https://docs.nvidia.com/cuda/cuda-programming-guide/index.html
2. NVIDIA. *CUDA C++ Best Practices Guide*. NVIDIA Developer Documentation, 2026. https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
3. NVIDIA. *Tensor Cores*. NVIDIA Official Website, 2026. https://www.nvidia.com/en-us/data-center/tensor-cores/
4. Williams, S., Waterman, A., Patterson, D. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4):65–76, 2009. https://doi.org/10.1145/1498765.1498785
5. Goodfellow, I., Bengio, Y., Courville, A. *Deep Learning*. MIT Press, 2016. https://www.deeplearningbook.org/
