---
title: "LoRA、QLoRA 与参数高效微调"
date: 2027-01-02T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从全量微调的显存账出发，解析 LoRA 的低秩更新、缩放与初始化、参数量估算、合并与多适配器，以及 QLoRA 的 NF4、双重量化和 paged optimizers，并给出 PEFT 代码与局限性分析。"
summary: "LoRA 用低秩矩阵 BA 表示权重更新，大幅减少可训练参数与优化器显存；QLoRA 进一步把冻结基座量化到 4-bit NF4。本文给出公式、参数量例子、Hugging Face PEFT 代码及与全量微调的对比。"
categories: ["Post-training"]
tags: ["LoRA", "QLoRA", "PEFT", "参数高效微调"]
series: ["后训练与对齐"]
weight: 50
ShowToc: true
math: true
---

把一个大模型适配到新任务，最直接的做法是全量微调（Full Fine-Tuning）：更新所有参数。但当模型达到十亿乃至千亿参数时，优化器状态、梯度和多任务部署成本会迅速失控。参数高效微调（Parameter-Efficient Fine-Tuning，PEFT）只训练少量新增或选定的参数，同时冻结绝大部分预训练权重。LoRA 与 QLoRA 是其中最流行的两种方法：前者用低秩分解表示权重更新，后者进一步把冻结的基座量化到 4-bit，让单卡微调更大模型成为可能。本文讨论它们的原理、实现与边界；SFT 数据与 Chat Template 基础见 [/posts/post-training-sft-instruction-chat/](/posts/post-training-sft-instruction-chat/)。

## 全量微调到底贵在哪里

设模型有 \(N\) 个参数，使用常见的混合精度 AdamW 训练。显存中的主要静态占用包括：BF16 权重 \(2N\) 字节、BF16 梯度 \(2N\) 字节、FP32 主权重 \(4N\) 字节，以及 Adam 的一阶、二阶动量 \(8N\) 字节，合计约 \(16N\) 字节。对 7B 模型，仅这些状态就约为 \(112\) GB，还不包括激活值、临时缓冲和通信开销。激活显存通常随批量大小、序列长度、层数和隐藏维度增长，在长上下文训练中甚至成为主导项。除此之外，每个下游任务都保存一份完整模型副本，部署和切换成本也很高；全量更新还更容易导致通用能力回退。

PEFT 的思路是：让基座权重 \(W_0\) 保持冻结，只训练一小部分参数。Adapter 方法在层间插入小型瓶颈模块；LoRA 则直接在权重矩阵上做低秩增量；QLoRA 在 LoRA 的基础上量化冻结基座。它们都不改变“预训练知识保留在基座中”这一前提，因此特别适合多任务适配和资源受限场景。

## LoRA：低秩更新 \(\Delta W=BA\)

对一个线性层，输入为 \(x\in\mathbb R^k\)，输出为 \(h\in\mathbb R^d\)，预训练权重为 \(W_0\in\mathbb R^{d\times k}\)。LoRA 冻结 \(W_0\)，并参参数化权重更新为两个小矩阵的乘积：

\[
\Delta W=BA,
\qquad
B\in\mathbb R^{d\times r},\;
A\in\mathbb R^{r\times k},\;
r\ll\min(d,k).
\]

前向传播变为

\[
h=W_0x+\Delta W x
=W_0x+\frac{\alpha}{r}BAx,
\]

其中 \(\alpha\) 是缩放超参数，\(r\) 是秩。LoRA 论文的初始化是：\(A\) 按高斯分布随机初始化（例如 \(\mathcal N(0,\sigma^2)\)），\(B\) 初始化为全零。这样训练开始时 \(BA=0\)，模型与原始预训练模型完全一致；随着优化进行，梯度先更新 \(A\)，随后 \(B\) 也获得非零梯度，低秩更新逐渐学习到任务所需的偏移。只对 \(A\) 和 \(B\) 求梯度、分配优化器状态，\(W_0\) 不保存梯度。

缩放系数 \(\alpha/r\) 用来解耦秩与更新幅度。若固定 \(\alpha\) 而改变 \(r\)，有效更新尺度会随 \(1/r\) 变化；因此常见做法是让 \(\alpha\) 与 \(r\) 成比例（例如 \(r=8,\alpha=16\)），或在实验中把 \(\alpha/r\) 视为一个整体超参数。几个关键超参数的含义如下：

- **\(r\)**：低秩瓶颈的维度。常用 4、8、16、32、64；越大容量越强，但参数量和过拟合风险也上升。
- **\(\alpha\)**：缩放分子；常设为 \(r\)、\(2r\) 或固定值，需与 \(r\) 一起调节。
- **target_modules**：注入 LoRA 的线性层。常见选择是注意力的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 与 MLP 的 `gate_proj`、`up_proj`、`down_proj`；名称随模型架构而变。只适配注意力层更省参数，适配全部线性层通常质量更好。
- **其他**：LoRA dropout 用于正则化；bias 通常设为 `none`；embedding 和 `lm_head` 一般不作为默认目标。

### 参数量估算

每个被适配的 \(d\times k\) 矩阵增加 \(r(d+k)\) 个可训练参数，而原始矩阵有 \(dk\) 个参数。例如对一个 \(4096\times4096\) 的投影矩阵取 \(r=8\)，可训练参数为

\[
8\times(4096+4096)=65{,}536,
\]

只占原始 \(4096^2=16{,}777{,}216\) 个参数的约 \(0.39\%\)。再以一个 32 层、隐藏维度 4096、FFN 维度 11008 的 7B 级模型为例，对每层的 7 个线性投影（4 个注意力投影和 3 个 MLP 投影）全部加 \(r=16\) 的 LoRA：每层约 \(1{,}249{,}280\) 个可训练参数，32 层合计约 \(3{,}998\) 万个，而这些被适配线性层的基座参数约为 \(64.76\) 亿，比例约 \(0.62\%\)（不含 embedding 与归一化层）。这说明 LoRA 能把可训练参数和优化器状态降低一到两个数量级，但激活显存并不会因此自动消失。

### 推理合并与多适配器

训练完成后，可以把 LoRA 更新合并回基座权重：

\[
W_{\mathrm{merged}}
=W_0+\frac{\alpha}{r}BA.
\]

合并后的模型结构与普通模型完全相同，推理没有额外矩阵乘法，也不增加延迟。另一种部署方式是不合并：所有任务共享同一个冻结的 \(W_0\)，每个任务只保存自己的 \((A,B)\)，按请求切换或批量组合适配器，从而显著降低多任务存储成本。代价是需要适配器调度、额外的激活缓存，且不能像合并模型那样完全消除适配器计算开销。单任务追求最低延迟时通常选择合并；多租户、多任务快速切换时则适合保留多适配器。

## QLoRA：4-bit 基座上的 LoRA

QLoRA 的目标是进一步压缩冻结的基座权重，使更大的模型能在有限显存中微调。它把基座权重以 4-bit 存储，计算时按需反量化到 BF16，再与 BF16 的 LoRA 适配器做矩阵运算；基座依然冻结，只有适配器和少量统计量参与训练。其核心技术有三点：

1. **4-bit NormalFloat（NF4）**：针对近似零均值正态分布的权重设计的 4-bit 量化数据类型，采用分块量化与 absmax 缩放，量化的离散级别按正态分位数选取，以更好地保留高概率区域的精度。每个权重只需约 4 bit，另加每个块的量化常数。按 0.5 字节/参数估算，7B 基座权重约 3.5 GB，而 BF16 需要约 14 GB；实际占用还包含量化常数、适配器、激活和框架开销。
2. **双重量化（Double Quantization）**：第一层量化的每个块都有一个 absmax 常数，这些常数本身也占显存。双重量化把这些常数再做一次低比特量化（例如从 32-bit 量化到 8-bit，二级块大小通常取 256），论文报告平均每个参数可再节省约 0.37 bit，对 65B 模型约节省 3 GB。
3. **Paged Optimizers**：利用 NVIDIA 统一内存，在 GPU 显存出现尖峰时把优化器状态临时换页到 CPU，从而减少 OOM。它主要作为内存安全阀，不是加速手段；训练计算仍以 BF16 进行。

QLoRA 论文报告，使用 4-bit NF4 基座与 LoRA 可以在单张 48GB GPU 上微调 65B 级模型，并在其评测任务上保持与 16-bit 微调相当的效果。需要注意，这里的“4-bit”主要指权重存储；反向传播仍通过 BF16 适配器完成，长序列的激活显存依然存在，因此实践中常配合梯度检查点。QLoRA 也不等于更快的训练：反量化会带来额外计算，在部分硬件和配置下训练速度可能慢于 BF16 LoRA。它的优势是显存门槛和可训练的模型规模。

## 使用 Hugging Face PEFT 实现

下面用 `transformers` 与 `peft` 构建一个 QLoRA 训练配置。若只做普通 BF16 LoRA，去掉 `BitsAndBytesConfig` 与 `prepare_model_for_kbit_training`，直接以 BF16 加载基座并套用 `LoraConfig` 即可。

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model_id = "Qwen/Qwen2.5-7B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

训练时只有 LoRA 参数需要梯度，优化器也只为这些小矩阵维护状态；使用 `paged_adamw_8bit` 等优化器可以启用分页优化。若目标是单任务低延迟部署且基座为 BF16，可在训练后调用 `merge_and_unload()` 合并权重；对 4-bit 基座，通常需要先反量化到 16-bit 再合并，或者直接以适配器形式部署。关于 LoRA 与全量微调、SFT 的配合，可继续阅读 [/topics/post-training/](/topics/post-training/) 与 [/topics/inference-deployment/](/topics/inference-deployment/)。

## 与全量微调的对比及局限

LoRA 的优势很直接：可训练参数少、优化器显存低、训练产物小、基座保持不变、适合多任务适配，并且不容易破坏通用能力。对许多指令微调和领域适配任务，LoRA 能以远低于全量微调的成本达到接近的效果。但它不是免费的午餐：

- **容量瓶颈**：低秩分解假设任务更新位于低维子空间。若领域迁移很大、需要学习新的语言、工具调用行为或长链推理策略，小秩 LoRA 可能欠拟合，需要提高 \(r\)、扩大目标模块，甚至退回全量微调。
- **显存并未“无限”降低**：LoRA 省去的是基座梯度和优化器状态，激活值、长上下文注意力和临时缓冲仍可能成为瓶颈；QLoRA 也仍需为激活和适配器预留显存。
- **超参数与结构敏感**：\(r\)、\(\alpha\)、dropout 和 target_modules 的选择会显著影响效果；只适配某些投影层在简单任务上够用，在复杂任务上可能不足，最好用验证集做消融。
- **QLoRA 的额外代价**：量化误差会改变模型行为，反量化增加计算开销；双重量化、分页优化器依赖特定内核与硬件支持；4-bit 基座合并部署也比 BF16 LoRA 更麻烦。
- **评估不可省略**：参数高效不等于效果自动等价。应在目标任务、通用能力和安全性上同时评估，警惕小数据过拟合与格式退化。全量微调在最大容量和部署结构简单性上仍有优势，只是成本更高。

## 参考资料

1. Edward J. Hu, Yelong Shen, Phillip Wallis, et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
3. Neil Houlsby, Andrei Giurgiu, Stanisław Jastrzębski, et al. *Parameter-Efficient Transfer Learning for NLP*. ICML 2019. [arXiv:1902.00751](https://arxiv.org/abs/1902.00751)
4. Hugging Face. *PEFT*. Official documentation. [https://huggingface.co/docs/peft/index](https://huggingface.co/docs/peft/index)
5. Hugging Face. *PEFT: State-of-the-art Parameter-Efficient Fine-Tuning*. Official repository. [https://github.com/huggingface/peft](https://github.com/huggingface/peft)
