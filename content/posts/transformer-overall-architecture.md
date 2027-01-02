---
title: "Transformer 整体架构：Encoder、Decoder 与 Decoder-only"
date: 2026-12-27T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "梳理原始 Encoder-Decoder、Encoder-only 与 Decoder-only 三种 Transformer 骨架，并追踪从 token IDs 到词表 logits 的完整数据流。"
summary: "从 Vaswani 2017 的编码器-解码器出发，比较 BERT、T5/BART 与 GPT 系列的结构差异，解释 Decoder-only 成为主流大语言模型骨架的原因，并给出张量形状追踪和简化 PyTorch 接口。"
categories: ["Transformer Architecture"]
tags: ["Transformer", "Decoder-only", "Encoder-Decoder", "GPT", "自回归语言模型"]
series: ["Transformer 架构"]
weight: 10
ShowToc: true
math: true
---

Transformer 是当前大语言模型（LLM）的共同底座，但“Transformer”并不是单一结构。2017 年原始论文给出的是面向机器翻译的 **Encoder-Decoder**；随后 BERT 把 Encoder 单独拿出来做理解任务，GPT 则只保留带因果掩码的 Decoder 做自回归生成。理解三者的联系，比记住某一张网络框图更重要。本文属于 [Transformer 架构专题](/topics/transformer-architecture/)，重点讨论整体骨架与数据流；位置编码、注意力、归一化等部件会在同系列文章中展开。

## 1. 原始 Transformer：Encoder 与 Decoder 各司其职

Vaswani 等人在《Attention Is All You Need》中提出 Transformer，用自注意力替代循环结构。原始模型由若干层 Encoder 和若干层 Decoder 堆叠而成，每层都围绕“子层 + 残差连接 + LayerNorm”组织：

- **Encoder 层**：先对输入序列做多头自注意力，再经过逐位置前馈网络。自注意力没有因果掩码，每个源 token 都能看见整个源序列，因此得到双向上下文表示。
- **Decoder 层**：包含三个子层——带因果掩码的自注意力、对 Encoder 输出做交叉注意力（cross-attention）、逐位置前馈网络。因果掩码保证位置 \(t\) 只能关注 \( \le t \) 的已生成 token；交叉注意力以解码器状态为 Query，以编码器输出为 Key 和 Value，从而按需读取源序列信息。

设源序列长度为 \(S_{\mathrm{src}}\)，目标序列长度为 \(S_{\mathrm{tgt}}\)，模型宽度为 \(d\)，词表大小为 \(V\)。源 token IDs 形状为 \([B,S_{\mathrm{src}}]\)，经词嵌入与位置编码后得到 \([B,S_{\mathrm{src}},d]\)；编码器输出同样是 \([B,S_{\mathrm{src}},d]\)。解码器输入形状为 \([B,S_{\mathrm{tgt}},d]\)，最终经线性层与 softmax 得到 \([B,S_{\mathrm{tgt}},V]\) 的下一 token 分布。训练时目标序列右移一位作为监督，所有位置可并行计算损失。

## 2. 三种骨架的分化

### 2.1 Encoder-only：BERT 式双向编码器

BERT 只使用 Encoder，允许每个位置关注全序列，输出每个 token 的上下文表示。它通过掩码语言建模（MLM）和下一句预测进行预训练，擅长分类、抽取和检索式任务。由于没有自回归解码器，BERT 不能直接按“下一个 token”方式做开放生成；它的价值主要在表示学习，而不是通用文本生成。

### 2.2 Encoder-Decoder：T5 与 BART

T5 和 BART 保留了完整的编码器-解码器结构。T5 把所有任务统一成“输入文本到输出文本”，通过 span corruption 等去噪目标预训练；BART 则对加噪文本做去噪自编码，再让解码器重建原序列。它们的共同点是：编码器可以双向阅读输入，解码器在生成时通过交叉注意力反复访问输入，适合翻译、摘要、改写等条件生成任务。代价是模型包含两套参数和交叉注意力模块，训练目标也往往需要专门设计。

### 2.3 Decoder-only：GPT 式因果语言模型

GPT 系列只保留带因果掩码的 Decoder 堆叠，去掉交叉注意力，并在每个位置预测下一个 token。GPT-1 与 GPT-2 使用可学习位置嵌入和 GELU，GPT-2 进一步改用 Pre-Norm；GPT-2 展示了更大规模下的 zero-shot 迁移，GPT-3 进一步用少样本上下文学习把这一路线推到百亿乃至千亿参数。需要注意，“GPT 架构”是这一类自回归 Decoder-only Transformer 的统称，并非一个固定配置：现代模型常把可学习位置替换为 RoPE，把 LayerNorm 替换为 RMSNorm，把 GELU FFN 替换为 SwiGLU。整体接口仍是“token IDs 进，词表 logits 出”。

## 3. 一次前向的张量形状追踪

以 Decoder-only 模型为例，取 \(B=2\)、\(S=8\)、\(d=512\)、\(V=32000\)，并假设有 6 层、8 个头：

| 阶段 | 张量形状 | 说明 |
| --- | --- | --- |
| `input_ids` | \([2,8]\) | 整型 token IDs |
| token embedding | \([2,8,512]\) | 查表得到稠密向量 |
| 加位置信息 | \([2,8,512]\) | 位置编码广播后逐元素相加 |
| \(N\) 个 Block | \([2,8,512]\) | 残差主干始终维持该形状 |
| final norm | \([2,8,512]\) | 稳定进入输出层的数值尺度 |
| LM head | \([2,8,32000]\) | 每个位置一个词表 logits 向量 |

在每个 Block 内部，\([2,8,512]\) 会先被投影成 Query、Key、Value，再按 8 个头拆成 \([B,S,h,d_h]\) 并转置为 \([B,h,S,d_h]\)；示例中每个头维度 \(d_h=512/8=64\)。多头拼接回 \([2,8,512]\)，经过输出投影和残差相加后，再送入逐位置 FFN。整个主干中只有注意力会混合不同序列位置，FFN 只在每个 token 的特征维度上独立运算。

## 4. 为什么 Decoder-only 成为主流 LLM 架构

这一选择有工程与目标两方面的原因，但并不意味着 Decoder-only 对所有任务都严格最优。

**训练目标统一且监督密集。** 因果语言模型用同一段文本构造输入和标签：位置 \(t\) 的隐藏状态预测位置 \(t+1\) 的 token。由于因果掩码阻止看见未来，一次前向即可并行计算所有位置的损失，每个 token 都提供监督信号，不需要人工标注或任务特定的解码格式。经过大规模预训练后，模型还能通过提示中的上下文完成新任务，这比“为每个任务接一个头”更接近通用接口。

**推理路径与 KV Cache 更简单。** 自回归生成时，已处理前缀的 Key 和 Value 可以缓存，后续只需为新 token 计算注意力。纯 Decoder-only 模型只有因果自注意力，缓存结构单一；Encoder-Decoder 除了解码器自注意力的 KV，还要维护对编码器输出的交叉注意力 KV，并处理源端与目标端两套计算图。对于统一的超长上下文、批处理和推理系统，单一堆叠更容易做内核优化、量化和并行切分。这也是 [推理部署](/topics/inference-deployment/) 中大量优化围绕 Decoder-only 展开的原因。

**扩展性与生态惯性。** Decoder-only 堆叠的同质层便于张量并行、流水线并行和统一的算力扩展；没有交叉注意力带来的额外模块，整个参数预算都集中在同一个自回归主干上。GPT-3 之后，研究者发现继续扩大参数量与数据量能稳定改善少样本表现，进一步强化了这条路线。这里存在路径依赖：算法、分布式训练框架和推理内核共同围绕 Decoder-only 优化，形成正反馈。

**客观看待其局限。** 双向编码器在理解类任务上能以更低成本获得全局上下文；Encoder-Decoder 在翻译、摘要等输入到输出的条件生成上仍有结构优势，去噪目标也可能更充分地利用双向信息。T5、BART 及其后续工作并没有失效。准确的说法是：在“用统一目标训练一个可扩展、可提示、可自回归生成的通用模型”这一约束下，Decoder-only 在结构简洁性、训练信号密度和推理工程上取得了最好的综合平衡。

## 5. 简化 PyTorch 接口

下面的示例保留完整的数据流与形状，便于对照前文；注意力细节由同系列文章展开。这里的 Block 采用 Pre-LN、可学习位置嵌入和 `nn.MultiheadAttention` 作为教学示意，真实模型通常会用更高效的因果注意力实现。

```python
import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        S = x.size(1)
        causal = torch.triu(
            torch.ones(S, S, dtype=torch.bool, device=x.device), diagonal=1
        )
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_layers=6,
                 n_heads=8, max_seq=1024):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids):
        B, S = input_ids.shape
        assert S <= self.pos_emb.num_embeddings
        x = self.tok_emb(input_ids)                    # [B, S, d]
        pos = torch.arange(S, device=input_ids.device)
        x = x + self.pos_emb(pos)                      # [B, S, d]
        for block in self.blocks:
            x = block(x)                               # [B, S, d]
        x = self.norm(x)                               # [B, S, d]
        return self.lm_head(x)                         # [B, S, V]
```

这段代码把三个关键约定固定下来：残差主干的形状始终是 \([B,S,d]\)；因果性由注意力掩码保证；输出层把每个位置的隐藏状态映射成对整个词表的打分。至于这些 logits 如何转成概率和训练损失，可继续阅读 [Logits 与 Language Modeling Head](/posts/transformer-logits-lm-head/)；位置编码、自注意力、FFN 和归一化则分别见 [位置编码与 RoPE](/posts/transformer-positional-encoding-rope/)、[Self-Attention](/posts/transformer-self-attention/)、[Feed Forward Network](/posts/transformer-feed-forward-swiglu/) 与 [残差与归一化](/posts/transformer-residual-norm-block/)。

## 参考资料

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. *Attention Is All You Need*. 2017. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
2. Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. 2019. [https://arxiv.org/abs/1810.04805](https://arxiv.org/abs/1810.04805)
3. Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. *Language Models are Unsupervised Multitask Learners*. 2019. [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
4. Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, et al. *Language Models are Few-Shot Learners*. 2020. [https://arxiv.org/abs/2005.14165](https://arxiv.org/abs/2005.14165)
5. Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. 2020. [https://arxiv.org/abs/1910.10683](https://arxiv.org/abs/1910.10683)
6. Mike Lewis, Yinhan Liu, Naman Goyal, Marjan Ghazvininejad, et al. *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*. 2020. [https://arxiv.org/abs/1910.13461](https://arxiv.org/abs/1910.13461)
