---
title: "Knowledge Distillation：从教师到学生的知识压缩"
date: 2026-12-31T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 Hinton 的软标签与温度缩放讲起，介绍知识蒸馏的损失设计、特征与关系蒸馏，以及 LLM 中的白盒 logit 蒸馏、黑盒序列蒸馏和指令蒸馏，并讨论 MiniLLM、DistilBERT 与主要局限。"
summary: "从 Hinton 的软标签与温度缩放讲起，介绍知识蒸馏的损失设计、特征与关系蒸馏，以及 LLM 中的白盒 logit 蒸馏、黑盒序列蒸馏和指令蒸馏，并讨论 MiniLLM、DistilBERT 与主要局限。"
categories: ["Advanced Topics"]
tags: ["知识蒸馏", "Knowledge Distillation", "模型压缩", "MiniLLM"]
series: ["高级专题"]
weight: 40
ShowToc: true
math: true
---

> 知识蒸馏（Knowledge Distillation，KD）的核心想法很朴素：让一个小模型去学习大模型的“输出分布”，而不仅是硬标签。大模型的概率分布里包含类别之间的相似性、错误选项的相对可能性等额外信息，这些有时被称为“暗知识”。在 LLM 时代，蒸馏又从 logit 匹配扩展到了生成数据、推理过程和指令行为。

## 1.  背景：为什么要蒸馏

部署一个能力很强的模型，往往受限于延迟、显存、成本或端侧算力。直接把模型剪小会损失能力，重新训练一个大模型又代价高昂。蒸馏提供了一条压缩路径：先训练或拥有一个强教师模型，再训练一个较小的学生模型去模仿教师。教师可以是同任务的大型网络，也可以是同一个模型家族中更大的版本。

蒸馏与剪枝、量化、低秩适配不同：它改变的是训练目标，让学生从教师的软输出中获取更密集的监督信号。一个 one-hot 标签只告诉模型“正确答案是猫”，而教师的分布可能告诉它“这张图很像猫，也有点像猞猁，但完全不像汽车”。这种类别间关系在训练数据有限时尤其有价值。

## 2.  软标签与温度缩放

Hinton 等人在 2015 年的工作把蒸馏形式化为“教师软目标 + 学生预测”的匹配问题。教师对输入 \(x\) 产生 logits \(z_i\)，用温度 \(T\) 的 softmax 得到软标签：

\[
p_i^{(T)}=\frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}.
\]

\(T=1\) 时就是普通 softmax；\(T>1\) 会拉平分布，让原本很小的概率变得可见，从而暴露类别之间的相对关系；\(T\) 过大会让分布趋近均匀，反而丢失信息。学生的 logits 同样按温度 \(T\) 计算分布 \(q^{(T)}\)。训练目标通常由两部分组成：

\[
\mathcal{L}
=(1-\alpha)\,\operatorname{CE}(y,q^{(1)})
+\alpha\,T^2\,\operatorname{KL}\!\left(p^{(T)}\,\|\,q^{(T)}\right),
\]

其中 \(y\) 是真实标签，\(\alpha\) 平衡硬标签与软标签，\(T^2\) 用来补偿温度升高后软目标梯度约缩小到 \(1/T^2\) 的量级。不同论文和实现会把 KL 换成对软标签的交叉熵，或者使用不同的系数位置，但核心都是“硬标签保底、软标签提供结构信息”。

温度的选择是经验性的：分类任务中常用 \(T=2\) 到 \(T=5\) 左右，再配合 \(\alpha\) 调整；任务、教师质量和学生容量都会影响最优值。若教师本身欠拟合或过度自信，软标签也可能把错误自信传给学生，因此温度不是越高越好。

## 3.  特征蒸馏与关系蒸馏

只匹配输出层并不是唯一做法。**特征蒸馏**让学生中间层的表示去逼近教师的中间层表示，例如对隐藏状态做线性投影后计算均方误差，或对齐注意力图。这样监督信号能进入网络的中间计算，而不必只靠最后一层反传。**关系蒸馏**则关注样本之间或层之间的关系，例如让学生保留教师计算出的样本相似度矩阵、距离结构或注意力分布。它的动机是：知识不只存在于单个样本的输出中，也存在于“哪些样本相似、哪些特征共同出现”的结构里。

这些方法在卷积网络和 BERT 类模型中较常见。使用时的关键问题是投影维度、对齐哪几层、损失权重，以及教师和学生层数不一致时如何建立对应关系。强行对齐所有中间层有时会限制学生形成更适合自身容量的表示。

## 4.  LLM 蒸馏的几种形式

### 4.1 白盒 logit 蒸馏

如果能够访问教师模型的输出分布，就可以对每个位置做 token 级蒸馏。设词表大小为 \(V\)，教师和学生在位置 \(t\) 的 logits 分别为 \(z_t^{\text{tea}},z_t^{\text{stu}}\in\mathbb{R}^{V}\)，则可以对 softmax 分布计算 KL：

\[
\mathcal{L}_{\text{logit}}
=\sum_t \operatorname{KL}\!\left(
\operatorname{softmax}(z_t^{\text{tea}}/T)
\,\|\,
\operatorname{softmax}(z_t^{\text{stu}}/T)
\right).
\]

实际中词表很大，常只保留教师概率最高的 top-\(k\) 个 token 再重新归一化；若教师和学生词表不同，还需要建立 token 映射或只使用共享词表。白盒蒸馏信号密集，但需要同时加载教师和学生、保存或在线计算教师 logits，显存与工程成本较高。它通常与语言建模损失联合使用，而不是完全替代真实文本的下一 token 预测。

### 4.2 黑盒序列蒸馏与合成数据

若只能调用教师的文本输出，就无法逐 token 对齐分布，只能在序列层面学习。常见做法是让教师对一批提示生成回答、推理过程或解释，经过筛选后作为监督数据训练学生。这就是序列级蒸馏（sequence-level distillation）与指令蒸馏的常见形态。筛选可以基于最终答案正确性、规则校验、奖励模型分数或多次采样的一致性；后者也常被称为 rejection sampling：从教师采样多条候选，保留其中质量较高或答案正确的样本。

这种方法把“蒸馏”转化为数据工程。优点是接口简单，不受词表差异影响，也适合把专有模型的行为迁移到可部署的小模型；缺点是数据成本高、覆盖受提示分布限制，而且会继承教师的错误、风格和偏见。若只保留正确答案而丢弃多样化过程，学生可能学会套模板；若教师在某类任务上本来较弱，学生也很难超过教师。

### 4.3 代表工作：DistilBERT 与 MiniLLM

DistilBERT（Sanh 等，2019）把 BERT-base 压缩到约一半层数，移除了 token-type embedding 和 pooler，训练时结合软目标蒸馏、掩码语言模型损失和隐藏状态余弦相似度损失，并使用无标注文本。论文报告其参数量比 BERT-base 少约 40%，推理速度快约 60%，在 GLUE 上保留了约 97% 的语言理解性能。它说明了“预训练阶段蒸馏 + 结构精简”可以在通用 NLP 任务上取得实效。

MiniLLM（Gu 等，2023）关注生成式 LLM 蒸馏。论文指出，传统的逐 token 前向 KL 容易让学生把概率质量分配到教师概率很低的区域，导致生成时出现教师不会犯的错误；它改用反向 KL 目标，配合策略梯度、教师混合采样和长度归一化来优化学生策略。反向 KL 更倾向于“学生在教师有高概率的地方也保持高概率”，具有 mode-seeking 的性质，和生成任务更契合。这里的具体实现比一行损失函数复杂，但它提示我们：LLM 蒸馏不是把分类 KD 原样放大，而要面对序列长度、暴露偏差和生成分布的整体匹配。

一个简化的分类 KD 损失可以写成：

```python
import torch
import torch.nn.functional as F


def kd_loss(student_logits, teacher_logits, labels, T=2.0, alpha=0.7):
    hard = F.cross_entropy(student_logits, labels)
    log_student = F.log_softmax(student_logits / T, dim=-1)
    teacher_probs = F.softmax(teacher_logits / T, dim=-1)
    soft = F.kl_div(log_student, teacher_probs, reduction="batchmean") * (T * T)
    return (1.0 - alpha) * hard + alpha * soft
```

这段代码假设教师与学生共享标签空间，且输入是一批分类样本；用于语言模型时需要对序列维度做 shift 和掩码。

## 5.  优缺点与实践建议

蒸馏的主要收益是：把大模型的知识迁移到更小、更快的模型；利用软标签提供比 one-hot 更丰富的监督；在标注数据有限时改善泛化；通过合成数据把强模型能力带入可私有化部署的模型。它也有清晰的边界。第一，学生容量有限，教师越强并不意味着学生一定越好，容量差距过大时会出现“学不会”的瓶颈。第二，教师会犯错，白盒蒸馏可能放大过度自信，黑盒数据会继承错误和偏见。第三，生成式蒸馏需要关注 exposure bias：训练时学生看到的是教师或真实前缀，推理时看到的是自己生成的前缀。第四，合成数据的多样性、许可和评测污染需要治理，否则指标提升可能不可靠。

实践上，应先明确目标：是压缩同分布任务、迁移指令行为，还是提升特定推理能力。白盒蒸馏适合能拿到 logits、词表一致且追求密集信号的场景；黑盒序列蒸馏适合 API 教师和跨模型家族；特征/关系蒸馏适合有中间表示且结构可对齐的模型。无论哪种，都应保留真实数据损失作为锚点，并在领域外数据上检查学生是否只是记住了教师的表面风格。蒸馏与[后训练](/topics/post-training/)中的指令微调、偏好优化常常组合使用，而拒绝采样本身也属于[推理时计算](/posts/advanced-test-time-compute/)讨论的采样—筛选思路。

## 参考资料

1. Geoffrey Hinton, Oriol Vinyals, Jeff Dean. *Distilling the Knowledge in a Neural Network*. 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
2. Victor Sanh, Lysandre Debut, Julien Chaumond, Thomas Wolf. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. 2019. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
3. Yuxian Gu, Li Dong, Furu Wei, Minlie Huang. *MiniLLM: Knowledge Distillation of Large Language Models*. 2023. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)
4. Jianping Gou, Baosheng Yu, Stephen J. Maybank, Dacheng Tao. *Knowledge Distillation: A Survey*. 2021. [arXiv:2006.05525](https://arxiv.org/abs/2006.05525)
