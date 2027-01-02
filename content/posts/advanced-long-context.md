---
title: "Long Context：上下文窗口与长度扩展"
date: 2026-12-30T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从注意力复杂度、KV Cache 与 RoPE 位置编码出发，解释长上下文瓶颈，以及 Position Interpolation、NTK-aware scaling、YaRN 与 StreamingLLM 的思路和局限。"
summary: "从注意力复杂度、KV Cache 与 RoPE 位置编码出发，解释长上下文瓶颈，以及 Position Interpolation、NTK-aware scaling、YaRN 与 StreamingLLM 的思路和局限。"
categories: ["Advanced Topics"]
tags: ["Long Context", "位置编码", "RoPE", "YaRN", "StreamingLLM"]
series: ["高级专题"]
weight: 10
ShowToc: true
math: true
---

> 上下文窗口决定了模型在一次前向过程中能“看见”多少 token。它既是一个架构问题，也是一个训练数据、显存和产品取舍的问题。本文沿着“为什么需要—瓶颈在哪里—如何扩展—怎样评测”的顺序，梳理长上下文技术。

## 1.  Context Window：模型能看见多少

Transformer 的上下文窗口（Context Window）通常指一次请求中允许输入的 token 数，包含用户提示、检索到的文档、对话历史以及模型即将生成的输出。早期 BERT 使用 512 个 token，GPT-3 使用 2048，随后 4K、8K、32K、128K 乃至百万级窗口逐渐出现。驱动因素很直接：长文档问答要读完整本书或合同，代码助手要理解跨文件依赖，多轮对话要保持历史一致，few-shot 示例也可能占据大量位置。

但“支持 128K”与“能有效利用 128K”是两回事。模型可能在某个位置找到针句，却无法综合分散在全文中的证据；也可能在输入超过训练长度后困惑度迅速恶化。长上下文能力至少包含三个维度：**能装下**（位置编码和显存允许）、**能处理**（训练中见过足够长的依赖）、**用得好**（评测任务确实需要长距离整合）。后文讨论的方法主要解决第一个和第二个维度，第三个维度更多依赖数据与评测。

## 2.  瓶颈：二次计算与线性显存

标准自注意力为

\[
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,
\]

其中 \(Q\in\mathbb{R}^{n\times d_k}\)、\(K,V\in\mathbb{R}^{n\times d_v}\)，\(n\) 为序列长度。计算 \(QK^\top\) 需要 \(O(n^2d_k)\) 次运算，保存注意力矩阵需要 \(O(n^2)\) 显存。FlashAttention 通过分块和重计算减少显存读写，把注意力从“显存受限”变成更接近计算受限，但并未改变 \(O(n^2)\) 的渐近复杂度。

推理时，自回归解码还要为每一层缓存历史 token 的 Key 和 Value，即 KV Cache。对于 \(L\) 层、宽度 \(d\)、精度为 2 字节的模型，每个 token 约需 \(4Ld\) 字节：KV 两份、每份 \(Ld\) 个元素。以 32 层、隐藏维度 4096、FP16 的 7B 级模型为例，每 token 约 0.5 MiB，32K token 就达到约 16 GiB。上下文越长，显存占用和每步读取 KV Cache 的带宽开销都线性增长，长上下文推理的延迟和吞吐因此明显恶化。长上下文不是免费的容量，而是一种昂贵的计算资源。

## 3.  长度外推与位置编码

自注意力对输入排列本身是置换不变的，位置信息必须由位置编码注入。Rotary Position Embedding（RoPE）把查询和键的维度两两分组，并按位置 \(m\) 旋转：

\[
R_m=\begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix},\qquad
\theta_i=10000^{-2i/d}.
\]

旋转后内积满足

\[
\langle R_m q,\,R_n k\rangle=\langle q,\,R_{n-m}k\rangle,
\]

因此注意力打分只依赖相对距离 \(m-n\)。这种性质使 RoPE 在长文本中很受欢迎，但它并不自动保证长度外推：模型在长度 \(L\) 内训练时，只见过有限的相对距离。若直接在远大于 \(L\) 的长度上推理，高频维度会迅速振荡，低频维度又可能落在未见过的相位上，注意力分布会变得尖锐或弥散，困惑度随之上升。**外推（extrapolation）**指训练短、测试长；**扩展（extension）**通常还包括在长序列上继续训练或微调。

## 4.  常见长度扩展方法

### 4.1 Position Interpolation

Chen 等人提出的 Position Interpolation（PI）不改变 RoPE 的频率，而是把目标长度 \(L'\) 下的位置索引线性压缩回训练长度 \(L\) 的范围：

\[
m' = m\cdot \frac{L}{L'}.
\]

这样，原本在 \(L'\) 位置上的 token 被映射到 \([0,L)\) 内，相对位置仍落在模型见过的范围内。PI 实现简单，只需少量长文本继续训练即可把 2K 模型扩展到 8K 等长度；代价是位置分辨率被压缩，短距离的区分变粗，短上下文性能可能略有下降。它假设“位置连续”，因此通常比直接把模型丢给未见位置更稳定。

### 4.2 NTK-aware scaling

PI 对所有频率一视同仁，而 RoPE 的不同维度对应不同波长：高频维度负责局部区分，低频维度负责远距离结构。NTK-aware scaling 的思路是“按频率分配缩放”，保留高频维度以避免局部位置失真，同时放缓低频维度，让远距离内积仍落在合理范围。一种常见实现是调整 RoPE 的基频：

\[
b' = b\cdot s^{d/(d-2)},\qquad s=\frac{L'}{L}.
\]

当维度 \(d\) 较大时，最高频近似不变，最低频则被缩小约 \(s\) 倍。部分实现还会根据当前输入长度动态调整基频，称为 dynamic NTK。该方法通常不需要或只需很少微调，但具体缩放策略会随实现而异。

### 4.3 YaRN

YaRN 在 NTK 思路上更进一步。它把 RoPE 维度按波长分为高频、过渡和低频区域：高频维度基本不插值，低频维度充分缩放，中间区域用平滑 ramp 过渡，避免“一刀切”造成的位置扭曲。此外，YaRN 观察到扩展后注意力分布熵会变化，因此对注意力 logits 乘以温度系数来校正分布尖锐程度。Peng 等人的论文报告，YaRN 在较少训练数据和训练步数下即可完成上下文扩展，并能支持超过微调长度的外推。工程上它常以 RoPE scaling 配置的形式出现在推理框架中，但具体参数仍应由目标模型和训练长度决定。

## 5.  训练与评测：不仅是一个数字

任何位置缩放方法都需要数据配合。继续预训练或长上下文指令微调时，训练样本应包含真正的长距离依赖：跨章节问答、长代码仓库检索、多文档摘要、带干扰项的多跳推理，而不是把短句简单拼接后灌入。数据打包（packing）若把互不相关的文档拼进同一序列，需要设置正确的注意力掩码，否则模型会学到虚假的跨文档联系。

评测同样容易失真。Needle-in-a-Haystack 这类“大海捞针”测试把一句事实放进长文档，询问其内容，能检验基本检索，但任务过于局部：模型只需定位一个片段，不需要综合多个证据。模型可能在所有长度上满分，却在多跳问答、聚合统计或“中间遗忘”上失败。Liu 等人的研究发现，模型对上下文开头和结尾的信息利用更好，位于中间的证据更容易被忽略。更可靠的评测应覆盖不同位置、不同长度的多文档问答、摘要、代码理解、干扰项与冲突信息，并同时报告延迟和成本。

## 6.  Streaming 与“无限上下文”

StreamingLLM 从注意力分布中观察到一个现象：序列最开始的少量 token 往往会获得很高的注意力分数，充当“注意力汇聚点”（attention sink）。只要在滑动窗口中保留这几个初始 token，再拼接最近一段 token，模型就能在流式输入上保持稳定，而不必保存全部历史。训练时用带 sink 的窗口注意力，推理时即可用固定大小的 KV Cache 处理任意长度流。

但 StreamingLLM 并不是真正的无限记忆：它丢弃了窗口之外的旧内容，无法回答需要精确回溯远处事实的问题。它解决的是“流式生成不崩”和“显存恒定”的工程问题；真正的长期记忆仍要依赖检索、摘要压缩或外部存储。类似地，稀疏/滑动窗口注意力与线性递归模型也在从架构层面缓解 \(O(n^2)\) 与 KV Cache 增长，读者可分别参考[高效注意力](/posts/advanced-efficient-attention/)与[递归模型](/posts/advanced-recurrent-transformers/)两篇。

## 7.  局限

长上下文技术仍面临几组张力。第一，位置缩放和继续训练能扩展窗口，但模型对远距离信息的利用并不均匀，训练分布之外的长度仍可能退化。第二，全量注意力的计算与 KV Cache 成本随长度增长，128K 上下文的推理价格和首 token 延迟远高于短请求。第三，长上下文与 RAG 并非替代关系：把整个知识库塞进窗口既昂贵又容易被噪声淹没，按需检索、压缩和分层记忆往往更实际。最后，长上下文评测必须区分“检索到一个事实”和“理解整段材料”，否则很容易高估模型能力。

## 参考资料

1. Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, Yunfeng Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
2. Shouyuan Chen, Sherman Wong, Liangjian Chen, Yuandong Tian. *Extending Context Window of Large Language Models via Positional Interpolation*. 2023. [arXiv:2306.15595](https://arxiv.org/abs/2306.15595)
3. Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *YaRN: Efficient Context Window Extension of Large Language Models*. 2023. [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)
4. Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. *Efficient Streaming Language Models with Attention Sinks*. 2023. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
5. Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang. *Lost in the Middle: How Language Models Use Long Contexts*. 2023. [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)
