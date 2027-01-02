---
title: "模型部署：ONNX、Serving、CPU/GPU/NPU 与安卓本地推理"
date: 2027-01-02T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从模型导出、推理引擎到服务化监控，梳理 ONNX 与 ONNX Runtime 的作用，比较 CPU、GPU、NPU 的取舍，并讨论 Android 本地推理的可行路径、资源约束与工程注意事项。"
summary: "训练好的模型不会自动变成可用的服务。本文介绍 ONNX 导出与 ONNX Runtime 执行提供器、模型 Serving 的基本流程和 CPU/GPU/NPU 的差异，再落到 Android 端侧推理：模型怎么选、内存和功耗如何限制、常见框架与工具链怎么配合。"
categories: ["Inference & Deployment"]
tags: ["ONNX", "模型部署", "端侧推理", "Android", "推理引擎"]
series: ["推理与部署"]
weight: 60
ShowToc: true
math: true
---

把一个模型训练出来，到它能被应用稳定调用，中间要经过导出、图优化、选择推理引擎、批处理与调度、监控与扩缩容等环节。云端服务关心的是吞吐、尾延迟和 GPU 利用率；手机等端侧设备关心的是内存、功耗、发热和离线可用性。同一份模型在不同平台上的最优部署方式往往完全不同。

本文从模型格式和推理运行时讲起，再比较 CPU、GPU、NPU 的定位，最后讨论 Android 本地推理。主线是：**模型部署的关键不是“把权重复制过去”，而是让计算图、数值精度、内存布局和硬件能力匹配起来。**

## 1. 模型 Serving 的基本流程

一个典型的 LLM 服务链路可以拆成以下阶段：

1. **导出（Export）**：把训练框架中的模型转换为推理引擎可以加载的格式，例如 ONNX、TorchScript、TensorRT Engine、GGUF 等。
2. **优化（Optimize）**：进行常量折叠、算子融合、布局转换、量化、KV Cache 管理或 kernel 选择。相同模型在优化前后的速度可能相差数倍。
3. **运行时（Runtime）**：由推理引擎加载模型并执行计算，管理输入输出张量、动态形状、批处理与显存/内存。
4. **服务化（Serving）**：接收请求、排队、组 batch、流式返回 token，并在多副本之间负载均衡。
5. **观测与扩缩容**：监控吞吐（tokens/s）、首 token 延迟（TTFT）、每 token 延迟（TPOT/ITL）、错误率与 GPU 利用率，据此扩缩容。

对 LLM 来说，第 3、4 步还要处理自回归生成的特性：输出长度不确定、请求要逐步解码、每个请求都有 KV Cache、Prefill 与 Decode 的资源特征不同。这些特性决定了通用模型服务不能简单套用普通分类模型的批处理方式。

## 2. ONNX 与 ONNX Runtime

**ONNX（Open Neural Network Exchange）** 是一种开放的神经网络交换格式，用计算图描述算子、张量类型和属性。它的价值在于把“训练框架”和“推理引擎”解耦：一个模型可以在 PyTorch 中训练，导出为 ONNX，然后由不同硬件上的运行时执行。

**ONNX Runtime（ORT）** 是执行 ONNX 图的推理引擎，提供多种 **Execution Provider（EP，执行提供器）**：

- CPU EP：通用 x86/ARM CPU 后端，通常使用 MLAS、oneDNN 或厂商加速库；
- CUDA/TensorRT EP：在 NVIDIA GPU 上执行并利用 Tensor Core；
- DirectML / OpenVINO / CoreML / QNN 等：对接不同操作系统或加速硬件；
- 移动端提供 ONNX Runtime Mobile 与 Android/iOS 接口，可组合 NNAPI、XNNPACK 等后端。

ORT 会先对图做优化，例如消除恒等节点、常量折叠、算子融合和布局调整，再按 EP 能力分配算子。如果某个算子不被加速 EP 支持，ORT 可能把它回退到 CPU，这会在异构执行时引入拷贝和同步开销，因此部署前需要检查“哪些节点落在哪个 EP 上”。

从 PyTorch 导出 ONNX 的基本示例如下：

```python
import torch

class ToyLM(torch.nn.Module):
    def __init__(self, vocab=32000, hidden=256):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.proj = torch.nn.Linear(hidden, vocab)

    def forward(self, input_ids):
        h = self.embed(input_ids)
        return self.proj(h)

model = ToyLM().eval()
dummy = torch.randint(0, 32000, (1, 16), dtype=torch.long)

torch.onnx.export(
    model,
    (dummy,),
    "toy_lm.onnx",
    input_names=["input_ids"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq"},
        "logits": {0: "batch", 1: "seq"},
    },
    opset_version=17,
)
```

加载并运行时可以使用：

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("toy_lm.onnx", providers=["CPUExecutionProvider"])
ids = np.random.randint(0, 32000, size=(1, 16), dtype=np.int64)
logits = sess.run(None, {"input_ids": ids})[0]
print(logits.shape)  # (1, 16, 32000)
```

真实的 LLM 导出比玩具模型复杂：需要处理动态序列长度、KV Cache 作为输入/输出、注意力算子的融合与硬件支持；不同 ONNX 工具链对这些模式的支持不同。常见做法是使用专门的导出流程（例如 Hugging Face Optimum 的 ONNX 导出）或推理框架（如 ONNX Runtime GenAI）来处理 KV Cache 与解码循环，而不是把一个包含整个生成过程的大图硬导出。

## 3. CPU、GPU 与 NPU 的取舍

三类硬件都能做推理，但擅长的场景不同：

| 维度 | CPU | GPU | NPU |
| --- | --- | --- | --- |
| 计算单元 | 少量通用核心 + SIMD 向量单元 | 大量并行核心 + Tensor Core 等矩阵单元 | 专用矩阵/向量加速单元 |
| 内存带宽 | 较低，与系统内存共享 | 高带宽显存，独立或统一内存 | 通常带宽有限或共享系统内存 |
| 功耗与发热 | 中等，适合持续小负载 | 高，服务器/桌面常见 | 低功耗，端侧常见 |
| 软件生态 | 最成熟，框架覆盖广 | CUDA/ROCm/TensorRT 等成熟 | 厂商 SDK 分散，算子支持差异大 |
| 适合场景 | 小模型、低并发、边缘设备、预处理 | 大模型、高吞吐、训练与批量推理 | 固定算子组合、低功耗端侧加速 |

对 LLM 来说，Decode 阶段每生成一个 token 都要读取全部模型权重和 KV Cache，**内存带宽**常常比峰值算力更关键。GPU 的高带宽使其在批量推理上优势明显；CPU 在 batch 小、模型小或量化良好的场景下也能有不错的表现；NPU 则在手机、PC 等功耗受限设备上提供能效优势，但通常需要模型经过特定量化与图转换，且算子不支持时可能退化或回退。

## 4. Android 本地推理：可行路径与约束

在 Android 上本地运行 LLM，首先面对的是资源限制。手机的 RAM 与系统、相机、应用共享，散热空间有限，连续推理几十秒就可能触发热降频；同时应用包体和模型存储也受限。一个 4-bit 量化的 7B 模型权重约 3.5 GB，再加上 KV Cache、运行时与系统占用，对普通手机的 8–12 GB 内存已经很紧张。因此端侧常见的是 1B–3B 级别模型或更小的任务专用模型；7B 以上模型更适合高内存设备、离线演示或配合强烈量化与服务化裁剪。

常见的端侧推理路径包括：

- **llama.cpp**：基于 C/C++ 的推理引擎，使用 GGUF 格式，支持 CPU 与多种 GPU 后端，可通过 NDK 构建后在 Android 上运行，也常通过 JNI 集成进 Android 应用。它适合 GGUF 量化模型，工具链直接，但需要自己处理模型管理、线程数、GPU 卸载层数与 UI 交互。
- **LiteRT（原 TensorFlow Lite）**：Google 面向移动与边缘设备的运行时，提供 GPU delegate 与硬件加速接口；适合较小模型或已经转换为相应格式的模型。对于完整 LLM，还需要处理动态形状、KV Cache 与算子支持问题。
- **ONNX Runtime Mobile**：使用 Android AAR 集成，配合 XNNPACK、NNAPI 或厂商 EP 执行 ONNX 模型；优点是跨平台与图优化成熟，但 LLM 的 KV Cache 动态形状和算子覆盖需要验证。
- **MLC-LLM 等编译型方案**：通过 TVM 等编译栈把模型编译到手机 GPU（Vulkan/OpenCL）或 CPU，能利用移动 GPU 的并行能力，但构建与调优成本更高。

以 llama.cpp 为例，在 Android 设备上运行通常需要先在本地或 CI 中交叉编译出可执行文件或动态库，然后把量化模型推送到设备测试。下面是一个示意命令（需要设备上有对应的可执行文件）：

```bash
# 将 GGUF 模型和 llama.cpp 程序放到设备的临时目录（示意）
adb push model.Q4_K_M.gguf /data/local/tmp/
adb shell "cd /data/local/tmp && ./llama-cli -m model.Q4_K_M.gguf -p '你好' -n 64 -c 2048 -t 4"
```

实际应用不会让用户通过 `adb shell` 运行命令行，而是把推理代码编译为 JNI 库或独立进程，在 Android 生命周期内管理模型加载、线程、内存与取消操作。还要注意：Android 对后台进程、内存回收与 CPU 调度有严格限制，长时间推理应考虑前台服务、分块生成、及时释放 KV Cache，并在真机上测试发热与电量。

## 5. 部署选型与常见陷阱

选择部署方案时，先明确优化目标：是追求最低延迟、最高吞吐、最低单位成本，还是设备离线可用？云端高并发通常选择 vLLM、TensorRT-LLM、SGLang 等专用推理引擎；跨平台小模型可以优先 ONNX Runtime；端侧离线对话可考虑 llama.cpp 或 LiteRT 等。导出格式、量化方案和 kernel 支持必须一起验证，不能只看模型在训练框架里的精度。

常见陷阱包括：

- **只测模型文件大小，不测实际内存**：KV Cache、临时激活与运行时开销可能让峰值内存远高于权重文件。
- **忽略动态形状**：固定序列长度导出的图在变长输入下可能重编译、回退或报错，长上下文时更明显。
- **加速器算子不匹配**：NPU/GPU EP 只覆盖部分算子，回退到 CPU 后可能出现频繁的数据拷贝，实际速度反而不如纯 CPU。
- **忽视量化后的质量变化**：端侧量化通常是 W4A16，任务相关评测比单纯看困惑度更重要。
- **缺少监控与降级**：服务需要记录 TTFT、TPOT、吞吐和错误率，并在显存不足或设备过热时降级到更小模型或限制生成长度。

部署不是模型的附属步骤，而是决定模型能否被使用的工程系统。理解从计算图到硬件的每一层约束，才能让同一个模型在服务器和手机上各自发挥合适的性能。

## 参考资料

1. ONNX 官方网站与规范. https://onnx.ai/
2. ONNX Runtime 文档. https://onnxruntime.ai/docs/
3. ONNX Runtime GenAI 官方仓库. https://github.com/microsoft/onnxruntime-genai
4. llama.cpp 官方仓库. https://github.com/ggml-org/llama.cpp
5. Google AI Edge. *LiteRT 文档*. https://ai.google.dev/edge/litert
6. MLC LLM 项目. https://llm.mlc.ai/
