---
title: "Multimodal LLM 与 Vision Encoder"
date: 2027-01-01T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "拆解多模态大模型的三段式结构：ViT/CLIP/SigLIP 视觉编码器、MLP 或 Q-Former 连接器、以及 LLM；讨论视觉 token 成本、训练阶段与幻觉等局限。"
summary: "拆解多模态大模型的三段式结构：ViT/CLIP/SigLIP 视觉编码器、MLP 或 Q-Former 连接器、以及 LLM；讨论视觉 token 成本、训练阶段与幻觉等局限。"
categories: ["Advanced Topics"]
tags: ["多模态", "Vision Encoder", "CLIP", "SigLIP", "LLaVA"]
series: ["高级专题"]
weight: 50
ShowToc: true
math: true
---

> 让语言模型“看懂”图像，最直接的做法不是从零训练一个多模态网络，而是复用已经很强的视觉编码器和语言模型，在两者之间接一个连接器。这个三段式结构支撑了 LLaVA、BLIP-2 等一批模型，也决定了分辨率、token 成本和能力边界。

## 1.  基本架构：视觉编码器 + 连接器 + LLM

典型的视觉语言模型由三部分组成：

1. **视觉编码器** \(f_\theta\)：把图像 \(I\) 编码为视觉特征 \(X_v=f_\theta(I)\in\mathbb{R}^{N_v\times d_v}\)，其中 \(N_v\) 是视觉 token 数，\(d_v\) 是视觉特征维度；
2. **连接器（connector/projector）** \(g_\phi\)：把视觉特征映射到 LLM 的嵌入空间，得到 \(H_v=g_\phi(X_v)\in\mathbb{R}^{N_v'\times d}\)；
3. **LLM**：把文本 token 的嵌入与视觉 token 的嵌入拼接成序列，自回归地生成文本。

一种常见写法是

\[
[\,H_v;\; E_{\text{text}}(x_1),\dots,E_{\text{text}}(x_m)\,],
\]

其中 \(E_{\text{text}}\) 是 LLM 的词嵌入层，\(H_v\) 被放在提示中对应图像占位符的位置。LLM 并不“直接看见像素”，它看到的是连接器输出的向量序列。因此，视觉编码器的特征质量、连接器的信息保留程度，以及视觉 token 的数量，共同决定了模型最终能看到什么。

## 2.  Vision Encoder：从 ViT 到 CLIP 与 SigLIP

### 2.1 ViT：把图像变成 patch 序列

Vision Transformer（ViT）把 \(H\times W\) 的图像切成 \(P\times P\) 的 patch，得到 \(N=HW/P^2\) 个 patch，每个 patch 展平后线性投影为一个 token，再加上位置编码，送入标准 Transformer 编码器。例如 \(336\times336\) 的图像、\(14\times14\) 的 patch 会产生 \(24\times24=576\) 个视觉 token。ViT 的优势是结构统一、容易扩展，在大规模数据预训练后可以超过当时的卷积网络；它的局限是注意力对所有 patch 全连接，token 数随分辨率平方增长。

### 2.2 CLIP：对比学习对齐图文

CLIP 使用图像编码器和文本编码器，分别把一批图像和对应文本映射到同一向量空间，再在 batch 内做对比学习：正确配对的图文相似度要高，错误配对要低。其对称的 InfoNCE 目标可简写为

\[
\mathcal{L}
=-\frac{1}{B}\sum_{i=1}^{B}
\log\frac{\exp(\operatorname{sim}(I_i,T_i)/\tau)}
{\sum_{j=1}^{B}\exp(\operatorname{sim}(I_i,T_j)/\tau)},
\]

再加上文本到图像方向的对称项，其中 \(\operatorname{sim}\) 通常为余弦相似度，\(\tau\) 是可学习温度。CLIP 的价值在于学到的视觉特征具有很好的语义对齐和零样本迁移能力，因此常被直接拿来作为多模态 LLM 的视觉骨干，并在训练时冻结或只做少量微调。

### 2.3 SigLIP：逐对 sigmoid 替代 softmax

SigLIP 把图文匹配看成对每个图文对的二分类问题，使用 sigmoid 损失而不是 batch 内 softmax 归一化。这样正样本与负样本的损失可以逐对计算，不依赖整个 batch 的全局配分函数；论文指出这种形式在较小 batch 下也更有效率，并且便于扩展到大规模图文数据。CLIP 与 SigLIP 都是对比学习预训练，但 SigLIP 的视觉编码器在不少开源多模态模型中被采用。选择哪一个，通常取决于预训练数据、分辨率、许可和下游微调效果，而不是单看某一个指标。

## 3.  视觉 token 如何进入 LLM

### 3.1 MLP 投影器

最朴素的做法是对每个视觉 token 做一个线性层或两层 MLP，把它从 \(d_v\) 维映射到 \(d\) 维，然后直接拼进语言模型输入。LLaVA 原始论文使用一个可训练的线性投影，把 CLIP 视觉特征映射到 LLM 词嵌入空间；后续变体常用两层 MLP 并配合更高分辨率输入。这种连接器参数量小、训练稳定、实现简单，而且不压缩视觉 token 数，因此保留了更多细粒度信息。代价是视觉 token 直接占用 LLM 的上下文，高清图像可能产生几千个 token。

### 3.2 Q-Former 与查询式连接器

BLIP-2 提出 Q-Former（Querying Transformer）：准备一组固定数量的可学习 query token，让它们通过自注意力和交叉注意力与冻结的图像编码器特征交互，最终输出固定长度的视觉查询表示。这样无论输入图像多大，送入 LLM 的视觉 token 数都可以由查询数量决定，例如 32 个 query。BLIP-2 采用两阶段训练：第一阶段在冻结图像编码器的基础上做视觉语言表示学习，使用图文对比、图文匹配、图像描述等目标；第二阶段冻结 LLM，训练 Q-Former 与投影层，把视觉查询接到 LLM 的生成目标上。Q-Former 的优点是压缩 token、便于适配不同 LLM；缺点是固定数量的 query 可能丢失密集细节，训练也更复杂。

其他连接器还包括交叉注意力层、Perceiver 风格的 resampler、动态 token 选择与池化等。它们都在回答同一个问题：**用多少个视觉 token、在什么位置、以多高的保真度把图像信息交给 LLM**。

### 3.3 分辨率与 token 成本

视觉 token 数直接进入 LLM 的上下文长度。以 \(336\times336\)、patch 大小 14 为例，约 576 个 token；若直接在 \(896\times896\) 上切 patch，就会得到 \(64\times64=4096\) 个 token。虽然增大分辨率能改善小字、表格和细粒度物体识别，但注意力计算随总序列长度平方增长，KV Cache 也随之膨胀，推理延迟和成本上升。动态切图、任意分辨率编码、视觉 token 池化或查询压缩，都是在这对矛盾之间取平衡。工程上还要注意“视觉 token 是否真的被模型利用”，而不是只看上下文里塞了多少 token。

## 4.  训练流程：先对齐，再指令微调

多模态 LLM 的训练通常分阶段进行。**第一阶段是预训练对齐**：在海量图文对上训练连接器，常冻结视觉编码器和 LLM，只让投影层学习“视觉特征该落到语言嵌入空间的哪里”。这一阶段的目标可以是图文对比、图像描述或下一 token 预测，重点是把两个模态的表示接上。**第二阶段是指令微调**：用图像问答、描述、OCR、定位、多轮对话等数据训练模型，通常解冻连接器和 LLM（有时也用 LoRA），视觉编码器仍常冻结以节省显存。LLaVA 就是先用图文对训练投影器，再用多模态指令数据训练投影器与 LLM，展示了用相对少量数据构建通用视觉助手的路径。

阶段划分不是固定的。更强的高分辨率模型可能增加视觉编码器微调、动态分辨率适配、多任务数据和更复杂的采样策略；也有模型选择端到端训练视觉编码器，以换取更强的细节感知，但计算和数据成本更高。

## 5.  其他模态

同一套“编码器 + 连接器 + LLM”的思想可以扩展到音频、视频和传感器数据。音频通常用声学编码器提取帧级或片段级特征，再经投影器送入 LLM；视频则在时间维度采样帧，使用图像编码器逐帧编码，或加入时序 Transformer、时间池化来减少 token。视频的难点是时空信息量大、token 成本高、事件边界和因果顺序难以用少量帧表达。全模态模型往往共享一个 LLM 主干，为不同模态配置各自的编码器和投影器，再通过交错掩码或特殊标记对齐。模态越多，数据配比、对齐质量和评测难度也越高。

## 6.  局限与评估

多模态 LLM 最常被讨论的问题是**幻觉**：模型生成图像中不存在的物体、错误的文字或想当然的关系。原因可能包括视觉编码器分辨率不足、连接器压缩丢失细节、语言先验压过视觉证据，以及训练数据中的偏差。OCR、计数、空间关系、细粒度识别和小目标检测仍然困难，单纯增大 LLM 并不总能解决。视觉 token 的成本也限制了高分辨率、多图、长视频场景的实用性。

评估同样不能只看通用图文问答分数。需要区分感知（物体、属性、OCR）、推理（空间、因果、多步）、指令遵循和安全等维度，并警惕测试集泄漏与语言偏见。对实际系统而言，把视觉编码器的分辨率、连接器的 token 数、训练数据分布和失败案例放在一起分析，往往比只比较一个总排行榜更有价值。多模态模型也常与[检索增强生成](/posts/advanced-rag/)结合，用外部知识补足视觉证据之外的上下文。

## 参考资料

1. Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. 2020. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
2. Alec Radford, Jong Wook Kim, Chris Hallacy, et al. *Learning Transferable Visual Models From Natural Language Supervision*. 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
3. Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee. *Visual Instruction Tuning*. 2023. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
4. Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi. *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. 2023. [arXiv:2301.12597](https://arxiv.org/abs/2301.12597)
5. Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer. *Sigmoid Loss for Language Image Pre-Training*. 2023. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
