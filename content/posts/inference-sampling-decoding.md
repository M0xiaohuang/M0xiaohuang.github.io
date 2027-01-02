---
title: "采样策略：Greedy、Temperature、Top-k、Top-p 与 Beam Search"
date: 2026-12-30T22:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "系统梳理自回归解码中的贪心搜索、温度采样、Top-k、Top-p、重复惩罚与束搜索，给出数学定义、对比表和可运行的 PyTorch 示例。"
summary: "同一个模型配上不同的解码策略，会得到风格迥异的文本。本文从 logits 与概率分布出发，解释常见采样与搜索方法的原理、参数影响和工程取舍。"
categories: ["Inference & Deployment"]
tags: ["采样策略", "Temperature", "Top-p", "Beam Search", "解码"]
series: ["推理与部署"]
weight: 20
ShowToc: true
math: true
---

> 模型每步只输出一组 logits，真正决定下一个 token 的是解码策略。本文属于[推理与部署](/topics/inference-deployment/)系列，讨论如何从一个概率分布里选 token，以及不同选法为什么会显著改变生成质量。生成循环与缓存机制可先阅读[自回归生成与 KV Cache](/posts/inference-autoregressive-kv-cache/)。

## 1. 从 logits 到概率分布

设词表大小为 \(V\)，模型在当前上下文下输出 logits 向量 \(z\in\mathbb{R}^{V}\)。Softmax 把它变成概率分布：

\[
p_i=\frac{\exp(z_i)}{\sum_{j=1}^{V}\exp(z_j)},\quad i=1,\ldots,V
\]

语言模型训练时最小化真实 token 的负对数似然，因此 \(p\) 的绝对数值不必被当作“校准过的置信度”；它只需要在候选之间保持有用的相对排序。解码策略要回答两个问题：**候选集合取多大**，以及**按什么分布随机选择**。前者决定是否截断长尾，后者由温度、Top-k、Top-p 等参数控制。需要注意，softmax 对给所有 logits 加同一个常数不变，但温度会破坏这种平移不变性，所以比较不同解码配置时应使用模型原始的 logits，而不是手工平移后的版本。

## 2. Greedy Decoding 与 Temperature

**贪心解码**每一步取概率最大的 token：

\[
y_t=\arg\max_{i}\,p_i=\arg\max_{i}\,z_i
\]

它完全确定、实现简单、速度最快，适合事实问答、代码补全中追求稳定输出的场景。但“每一步局部最优”不等于“整段序列最优”：贪心容易陷入重复，生成文本也可能平淡、缺少变化。另外，贪心对数值微小的扰动和实现细节比较敏感，并不保证全局最优。

**温度采样**在 softmax 之前把 logits 除以温度 \(T>0\)：

\[
p_i^{(T)}=\frac{\exp(z_i/T)}{\sum_{j=1}^{V}\exp(z_j/T)}
\]

当 \(T<1\) 时，原先较大的 logits 被相对放大，分布更尖锐，采样更接近贪心；当 \(T>1\) 时，差距被缩小，分布更平坦，低概率 token 获得更多机会；\(T\to 0^{+}\) 时极限退化为贪心。温度不改变 logits 的排序，只改变分布的熵和采样随机性。很多框架把 \(T=0\) 特判为直接取 argmax，因为数学上 \(z_i/0\) 无定义。温度过高会把大量不通顺的尾部 token 放进候选，温度过低则即使配合 Top-p 也可能退化得接近贪心，因此温度通常与截断策略联合使用。

## 3. Top-k 与 Top-p：截掉长尾

**Top-k 采样**只保留概率最大的 \(k\) 个 token，把其余 token 概率置零后重新归一化，再按新分布采样。算法步骤如下：

1. 对概率（或 logits）降序排序；
2. 取前 \(k\) 个位置，其余位置掩码为 \(-\infty\)；
3. 对保留的 logits 重新做 softmax，得到截断分布；
4. 从该分布中随机采样一个 token。

\(k=1\) 等价于贪心，\(k=V\) 等价于不做 Top-k。Top-k 的问题是候选数是固定的：当模型很确定时，\(k=50\) 仍可能保留许多几乎没有意义的尾部 token；当分布较平坦、需要更多候选时，\(k=50\) 又可能过早截断合理选项。Fan 等人在故事生成工作中系统使用了 Top-k 采样并讨论了这一取舍。

**Top-p 采样**（nucleus sampling，核采样）改为按累计概率动态决定候选数。把概率从大到小排列为 \(p_{(1)}\ge p_{(2)}\ge\cdots\)，定义累计和 \(C_k=\sum_{i=1}^{k}p_{(i)}\)，取最小的 \(k\) 使 \(C_k\ge p\)，只在这个前 \(k\) 个 token 组成的“核”上重新归一化并采样。例如 \(p=0.9\) 时，如果前三个 token 的概率是 \(0.55,0.25,0.15\)，累计和为 \(0.95\ge 0.9\)，候选集就是这三个；如果前两个已经达到 \(0.92\)，候选集就只有两个。\(p\) 越大候选越多，\(p=1\) 不做截断；实现中必须保证至少保留一个 token，避免极小的 \(p\) 把所有概率都删掉。Top-p 的候选数随分布形状变化，在模型较确定时自动收缩、在分布平坦时自动扩张，因此在开放生成中常比固定 \(k\) 更稳健。Holtzman 等人的论文指出，纯最大化或纯随机采样都容易产生退化文本，核采样在故事生成等任务上取得了更好的多样性—质量平衡。实际系统里通常先做温度缩放，再做 Top-k/Top-p 截断；具体顺序应以所用框架文档为准。

## 4. Repetition Penalty：抑制重复

自回归模型容易反复输出相同短语，**重复惩罚**在采样前直接修改已出现 token 的 logit。记已出现 token 的集合为 \(S\)，惩罚系数 \(\theta>1\)，一种常见实现是：

\[
z_i'=
\begin{cases}
z_i/\theta, & i\in S,\ z_i>0,\\
z_i\cdot\theta, & i\in S,\ z_i<0,\\
z_i, & i\notin S.
\end{cases}
\]

正 logit 除以 \(\theta\) 会变小，负 logit 乘以 \(\theta\) 会更负，两者都让已出现 token 的概率下降。Keskar 等人在 CTRL 的生成配置中使用了这种按符号缩放的重复惩罚。不同框架的实现并不统一：有的直接对所有已出现 token 做 \(z_i/\theta\)，这对负 logit 反而会提高其概率；有的使用加法式的 presence/frequency penalty，按是否出现或出现次数从 logit 中减去惩罚值；还有的只惩罚生成部分而忽略 prompt，或反之。因此复现结果时，除了看“repetition_penalty 等于多少”，还要确认符号处理、作用范围以及它与其他截断操作的先后顺序。Hugging Face Transformers 文档也提醒，生成配置中的多个处理器组合会显著影响最终分布。

## 5. Beam Search：在序列级别搜索

贪心只看当前一步，Beam Search 则同时保留 \(B\) 条候选序列（称为 beams）。每步对每条候选序列计算下一个 token 的分布，把所有可能的扩展按累计对数概率排序，保留得分最高的 \(B\) 个新序列，如此迭代到结束或达到最大长度。若只按对数概率相加打分，模型会系统性地偏好更短的序列（因为每多一个 token 就多一个小于 1 的概率因子），所以通常加入长度惩罚。一种常见形式是：

\[
s(Y)=\frac{1}{|Y|^{\alpha}}\sum_{t=1}^{|Y|}\log p(y_t\mid y_{<t},x)
\]

其中 \(Y\) 是候选序列，\(|Y|\) 是其长度，\(\alpha\ge 0\) 控制长度归一化强度：\(\alpha=0\) 不加惩罚，\(\alpha=1\) 做长度平均，\(\alpha>1\) 相对偏好更长序列；此外还有 GNMT 一类的加法式长度惩罚，具体形式因实现而异。工程实现还需处理结束符：某条序列生成 EOS 后要标记为完成，后续不能继续扩展，并决定何时提前停止（例如已有足够多完成序列，或最优可能得分不再改善）。Beam Search 由 Sutskever 等人在神经机器翻译中推广，适合输出空间相对封闭、追求高概率或参考式答案的任务，如翻译、摘要、语音识别中的解码；在开放对话和故事生成中，它往往产生保守、重复、缺乏惊喜的文本，而且计算与显存开销约为贪心解码的 \(B\) 倍。对于 LLM 的开放生成，随机采样通常更合适；若需要束搜索的稳定性，也应评估长度惩罚和候选多样性。

## 6. 对比与选型

| 方法 | 随机性 | 候选数量 | 优点 | 主要局限 | 典型场景 |
| --- | --- | --- | --- | --- | --- |
| Greedy | 无 | 1 | 简单、确定、最快 | 易重复、局部最优 | 事实问答、确定性抽取 |
| Temperature | 有 | 全部 \(V\) | 连续调节分布锐度 | 只调节形状，不截断长尾 | 作为其他采样的前置步骤 |
| Top-k | 有 | 固定 \(k\) | 计算简单、可控 | 候选数不随分布变化 | 传统语言模型生成 |
| Top-p | 有 | 动态最小核 | 自适应候选数，兼顾质量与多样 | 依赖排序，\(p\) 需按任务调 | 开放对话、故事、创意写作 |
| Beam Search | 无（除并列） | \(B\) 条序列 | 序列级搜索，输出稳定 | 开销大，开放生成易平淡 | 翻译、摘要、结构化输出 |

重复惩罚不是独立的候选选择策略，而是可以叠加在上述方法之前的 logit 处理器；它通常与采样配合，而不是替代采样。选型时还要考虑延迟和吞吐：Top-k/Top-p 的排序与过滤增加少量 CPU/GPU 开销；Beam Search 需要复制和管理多份 KV Cache，显存与计算随 \(B\) 增长，这也是服务系统需要[分页 KV 管理](/posts/inference-pagedattention-vllm/)与写时复制的场景之一。

## 7. PyTorch 实现示例

下面的函数依次应用重复惩罚、温度、Top-k、Top-p，然后采样。输入 `logits` 是形状为 \((V,)\) 的一维张量，`seen_ids` 是已经出现过的 token ID 列表；示例只处理单个序列的一步采样，生产实现应向量化到 batch 维并处理设备同步。

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def sample_next_token(logits, seen_ids, temperature=1.0,
                      top_k=0, top_p=1.0, repetition_penalty=1.0):
    logits = logits.float().clone()
    if repetition_penalty != 1.0 and len(seen_ids) > 0:
        ids = torch.as_tensor(seen_ids, dtype=torch.long,
                              device=logits.device).unique()
        vals = logits[ids]
        logits[ids] = torch.where(
            vals < 0, vals * repetition_penalty, vals / repetition_penalty
        )
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.numel())
        top_vals, top_idx = torch.topk(logits, k)
        filtered = torch.full_like(logits, float("-inf"))
        filtered.scatter_(0, top_idx, top_vals)
        logits = filtered

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        remove = cum_before >= top_p
        remove[0] = False  # 至少保留概率最大的一个 token
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(0, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())
```

这段代码把 Top-p 的判定写成“当前 token 之前的累计概率是否已经达到 \(p\)”：若达到，当前及之后的 token 都被移除，因此保留的正是使累计概率首次达到 \(p\) 的最小前缀，并强制保留第一个 token。对 batch 实现时，排序、累计和与掩码都要沿词表维进行，且同一 batch 的不同样本可以有不同的温度或 \(p\)。

## 8. 实践建议

- 需要可复现、接近事实的输出时，用低温度、Top-p 或直接贪心；需要创意和多样性时，可从中等温度配合 \(p=0.9\) 左右开始扫描，再按任务指标调整，而不是只看单条样例。
- 温度、Top-k、Top-p 会互相影响：先调温度决定分布形状，再用 Top-p 截断长尾，通常比同时大幅调整多个参数更容易定位问题。
- 重复惩罚属于“治疗症状”的启发式手段；若重复严重，应先检查提示词、上下文长度、模型本身和重复惩罚的作用范围，过大的惩罚会破坏正常的功能词复现。
- 在服务系统中，解码配置应作为请求级参数记录进日志和评测，而不是只存在全局默认值里；对开放生成通常不用 Beam Search，对翻译等封闭任务可将其作为基线。

相关主题可继续阅读[量化](/posts/inference-quantization/)、[FlashAttention](/posts/inference-flashattention/)与[边缘部署](/posts/inference-deployment-edge/)。

## 参考资料

1. Fan, A., Lewis, M., Dauphin, Y. "Hierarchical Neural Story Generation." ACL 2018. [arXiv:1805.04833](https://arxiv.org/abs/1805.04833)
2. Holtzman, A., Buys, J., Du, L., Forbes, M., Choi, Y. "The Curious Case of Neural Text Degeneration." ICLR 2020. [arXiv:1904.09751](https://arxiv.org/abs/1904.09751)
3. Sutskever, I., Vinyals, O., Le, Q. V. "Sequence to Sequence Learning with Neural Networks." NeurIPS 2014. [arXiv:1409.3215](https://arxiv.org/abs/1409.3215)
4. Keskar, N. S., McCann, B., Varshney, L. R., Xiong, C., Socher, R. "CTRL: A Conditional Transformer Language Model for Controllable Generation." 2019. [arXiv:1909.05858](https://arxiv.org/abs/1909.05858)
5. Hugging Face. "Generation strategies." Transformers Documentation. [https://huggingface.co/docs/transformers/en/generation_strategies](https://huggingface.co/docs/transformers/en/generation_strategies)
