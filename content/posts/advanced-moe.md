---
title: "MoE：Mixture of Experts 稀疏架构"
date: 2026-12-31T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "解释 Mixture of Experts 如何用路由器从多个 FFN 专家中稀疏激活少数专家，在增加参数容量的同时控制每 token 计算，并梳理负载均衡、容量因子、专家并行与代表模型。"
summary: "解释 Mixture of Experts 如何用路由器从多个 FFN 专家中稀疏激活少数专家，在增加参数容量的同时控制每 token 计算，并梳理负载均衡、容量因子、专家并行与代表模型。"
categories: ["Advanced Topics"]
tags: ["MoE", "Mixture of Experts", "稀疏架构", "Switch Transformer", "DeepSeekMoE"]
series: ["高级专题"]
weight: 30
ShowToc: true
math: true
---

> 稠密模型每增加一份参数，每个 token 的计算量也大致增加一份。Mixture of Experts（MoE）换了一个思路：把模型做大，但每个 token 只走其中一小部分。它让“总参数量”和“每 token 激活参数量”解耦，也因此带来了路由、负载均衡和分布式通信等新问题。

## 1.  动机：容量与计算解耦

在标准 Transformer 中，大部分参数位于前馈网络（FFN）。稠密模型的前向计算对每个 token 都使用同一组 FFN 权重，参数量、显存和计算量基本同步增长。MoE 把单个 FFN 替换为多个并行的 FFN“专家”，再用一个路由器为每个 token 选择少数几个专家。这样模型可以拥有很大的总参数容量，但每个 token 只激活 top-\(k\) 个专家，计算量主要由 \(k\) 和单个专家大小决定，而不是由专家总数决定。

这适合希望提升模型容量、却不想让每 token FLOPs 同比上升的场景。代价是总参数依然要存进显存或分布到多卡，MoE 并不能让显存占用也按激活比例缩小。

## 2.  MoE 层的结构

一个典型的 MoE 层包含 \(N\) 个专家 \(E_1,\dots,E_N\)，每个专家通常是一个两层 FFN；路由器是一个小型线性层。对输入 token 表示 \(x\in\mathbb{R}^{d}\)，路由器计算

\[
s=W_r x,\qquad p=\operatorname{softmax}(s),
\]

其中 \(W_r\in\mathbb{R}^{N\times d}\)。选择分数最高的 \(k\) 个专家：

\[
\mathcal{T}=\operatorname{TopK}(p,k),
\]

并把选中专家的输出按门控权重加权求和：

\[
y=\sum_{i\in\mathcal{T}}g_i(x)\,E_i(x),\qquad
g_i(x)=\frac{\exp(s_i)}{\sum_{j\in\mathcal{T}}\exp(s_j)}.
\]

Switch Transformer 使用 \(k=1\)，实现和通信最简单；GShard、Mixtral 等使用 \(k=2\)，让每个 token 同时经过两个专家。门控权重可以在选中的专家之间重新归一化，也可以直接使用原始概率。直观上，路由器在做一种“软性分桶”：不同 token 被送往不同的参数子集，希望专家逐渐形成分工。

## 3.  负载均衡与容量因子

MoE 最棘手的问题是路由崩塌。训练初期某些专家偶然获得更高分数，就会得到更多 token，从而得到更多梯度、变得更强，最终几乎所有 token 都涌向少数专家，其余专家闲置。为解决这个问题，Switch Transformer 等工作引入了可微的负载均衡辅助损失。一个常见形式是

\[
\mathcal{L}_{\text{aux}}=\alpha N\sum_{i=1}^{N} f_i P_i,
\]

其中 \(f_i\) 是分给专家 \(i\) 的 token 比例，\(P_i\) 是该专家门控概率的平均值，\(\alpha\) 是较小的权重系数。当所有专家负载均匀时，该乘积较小；若负载集中，损失会上升。实际实现中还会加入路由 z-loss、专家丢弃率监控或噪声门控等技巧。

另一个机制是容量因子（capacity factor）。系统为每个专家设置容量上限，例如每批 token 数除以专家数，再乘以一个略大于 1 的容量因子。超过容量的 token 可能被丢弃（token dropping），或绕过 MoE 层走残差连接。容量因子太大浪费显存和计算，太小则丢 token、损失信息；训练和推理的最优取值往往不同。也有实现采用无丢弃的路由或动态容量，但通信与负载控制会更复杂。

## 4.  总参数、激活参数与真实模型

MoE 模型常同时报告两个数字：总参数量决定存储和专家并行规模，激活参数量决定每 token 的主要计算量。以 Mixtral 8x7B 为例，它每层有 8 个专家、每 token 选择 2 个，总参数约 46.7B，而每 token 激活参数约 12.9B。名字里的“8x7B”容易让人误以为有 56B 参数，实际上注意力层和嵌入层是共享的，专家也不是各自完整的 7B 模型。理解这一点，才能正确估算显存和推理成本。

几个代表性工作展示了 MoE 的演进：

- **Sparsely-Gated MoE（Shazeer 等，2017）**：较早把稀疏门控 MoE 用于 LSTM 语言模型和机器翻译，提出 noisy top-k gating 与负载均衡辅助损失，验证了“超大参数、稀疏激活”的可行性。
- **GShard（Lepikhin 等，2020）**：把 MoE 与 Transformer 结合用于多语言翻译，采用 top-2 门控和自动分片，将模型扩展到约 600B 参数，并展示了专家并行的系统设计。
- **Switch Transformer（Fedus 等，2022）**：简化为 top-1 路由，系统化负载均衡损失、容量因子和训练稳定性技巧，把稀疏模型推进到万亿参数级。
- **Mixtral 8x7B（Jiang 等，2024）**：开源稀疏 MoE 解码器，每层 8 专家、top-2 路由，表明 MoE 可以成为通用开放模型的可行架构选择。
- **DeepSeekMoE（Dai 等，2024）**：针对专家冗余和专业化不足，提出细粒度专家分割与共享专家隔离。前者把 FFN 的隐藏维度切得更细、形成更多小专家，后者设置始终激活的共享专家承载通用知识，让路由专家更专注于差异化能力。

## 5.  专家并行与系统成本

当专家数量或模型规模超过单卡容量时，需要专家并行（Expert Parallelism）：不同专家放在不同设备上，token 路由后通过 all-to-all 通信把表示发送到对应设备，计算完再发回。通信量与“被路由的 token 数 \(\times\) 隐藏维度 \(\times\) top-\(k\)”相关，也和设备间带宽、负载是否均匀有关。若某些专家过热，对应设备会成为长尾；若批量太小，all-to-all 的固定延迟又难以摊薄。

因此 MoE 的推理成本不能只看激活参数。它还需要考虑：全部专家权重占了多大显存、跨卡通信能否被计算掩盖、批处理大小是否足以让每个专家忙碌、容量限制是否导致丢弃。训练时还要处理路由的离散选择、辅助损失权重、混合精度稳定性以及检查点体积。微调阶段则常见负载漂移：下游数据分布改变后，原本均衡的专家可能变得过载或闲置，需要监控路由分布，并决定是否训练路由器、使用 LoRA 还是全量微调。

## 6.  局限与讨论

MoE 并不等于“免费扩容”。首先，总参数量带来的存储成本仍然存在；其次，路由器可能学到的是 token 表面特征而非人类可解释的语义分工，专家专业化程度有限；再次，top-\(k\) 的硬选择使梯度只流向被选中专家，训练更依赖负载均衡和数据规模；最后，评测时必须同时报告激活参数、总参数、通信拓扑和实际吞吐，否则“某个 MoE 媲美更大稠密模型”的比较容易失真。

在架构谱系中，MoE 属于**条件计算**：它不改变注意力的连接模式，而是在 FFN 上做稀疏激活。它与[高效注意力](/posts/advanced-efficient-attention/)分别处理“token 之间如何交互”和“参数如何被使用”，现代大模型经常同时采用多种稀疏化手段。

## 参考资料

1. Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, Jeff Dean. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. 2017. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538)
2. Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*. 2020. [arXiv:2006.16668](https://arxiv.org/abs/2006.16668)
3. William Fedus, Barret Zoph, Noam Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. 2022. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
4. Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, et al. *Mixtral of Experts*. 2024. [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)
5. Damai Dai, Chengqi Deng, Chenggang Zhao, et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*. 2024. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)
