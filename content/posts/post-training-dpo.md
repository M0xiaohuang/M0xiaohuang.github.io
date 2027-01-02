---
title: "DPO：直接偏好优化"
date: 2027-01-01T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从 KL 正则化 RL 目标推导 DPO 的闭式最优策略、隐式奖励与偏好损失，给出带 prompt mask 的 PyTorch 实现，并讨论 β 的作用与离线偏好数据的局限。"
summary: "DPO 证明 KL 正则化 RL 目标可以重参数化为策略与参考模型的对数概率比，从而直接在偏好对上优化语言模型，无需显式奖励模型和在线采样。本文给出完整推导、代码与局限性分析。"
categories: ["Post-training"]
tags: ["DPO", "偏好优化", "RLHF", "对齐"]
series: ["后训练与对齐"]
weight: 30
ShowToc: true
math: true
---

RLHF 通过奖励模型和 PPO 把人类偏好转化成策略更新，效果显著，但训练管线包含奖励模型、critic、在线采样和大量超参数。直接偏好优化（Direct Preference Optimization，DPO）给出另一种视角：在 KL 正则化的强化学习目标下，最优策略与奖励之间存在闭式关系；把这个关系代入 Bradley-Terry 偏好模型后，奖励项可以被策略本身的对数概率比替代。于是，只需在固定的偏好对上做监督式优化，就能直接对齐语言模型。理解 RLHF 与 PPO 的背景可先阅读 [/posts/post-training-rlhf-ppo/](/posts/post-training-rlhf-ppo/)。

## 从 KL 正则化目标出发

设提示词为 \(x\)，回复为 \(y=(y_1,\dots,y_T)\)，策略为 \(\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t})\)，参考策略 \(\pi_{\mathrm{ref}}\) 通常是冻结的 SFT 模型。DPO 考虑与 RLHF 相同的正则化目标：

\[
\max_{\pi_\theta}\;
\mathbb E_{x\sim\mathcal D}\left[
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}\,r(x,y)
-\beta\,\mathbb D_{\mathrm{KL}}\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right)
\right],
\]

其中 \(r(x,y)\) 是未知的标量奖励，\(\beta>0\) 控制 KL 约束强度。这里并不需要知道 \(r\) 的具体形式；DPO 的关键是下面的代数变换。

## 闭式最优策略与隐式奖励

固定 \(x\)，上述目标是一个带 KL 正则的期望奖励最大化问题。其最优策略满足

\[
\pi^*(y\mid x)
=\frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right),
\]

其中归一化常数（配分函数）为

\[
Z(x)=\sum_{y}\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right).
\]

注意 \(Z(x)\) 只依赖提示词 \(x\)，与具体回复 \(y\) 无关。对最优策略的等式取对数并移项，可得

\[
r(x,y)
=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
\]

也就是说，奖励函数被“吸收”进了最优策略相对于参考策略的对数概率比；剩余的 \(\beta\log Z(x)\) 对同一提示词下的所有回复都是常数。

现在把奖励代入 Bradley-Terry 偏好模型。给定偏好对 \((x,y_w,y_l)\)，其中 \(y_w\) 优于 \(y_l\)，有

\[
\begin{aligned}
P(y_w\succ y_l\mid x)
&=\sigma\left(r(x,y_w)-r(x,y_l)\right)\\
&=\sigma\left(
\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right),
\end{aligned}
\]

因为 \(\beta\log Z(x)\) 在相减时抵消了。接下来用参数化策略 \(\pi_\theta\) 替换未知的 \(\pi^*\)，对偏好数据最大化该似然，就得到 DPO 损失：

\[
\mathcal L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D}
\left[
\log\sigma\left(
\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right)
\right].
\]

若定义隐式奖励

\[
\hat r_\theta(x,y)
=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
\]

则损失可以紧凑地写成

\[
\mathcal L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y_w,y_l)}
\left[\log\sigma\left(\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)\right)\right].
\]

这正是 Bradley-Terry 二元交叉熵，只不过奖励函数由策略和参考模型的对数概率比参数化。对序列 log 概率求和时，长度、token 化差异都会进入隐式奖励，因此它并不是一个经过良好校准的绝对奖励，而是一个用于同一提示词内比较的相对分数。

对损失求梯度可以更直观地理解更新方向。记 \(\Delta=\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)\)，忽略参考模型（它被冻结），有

\[
\nabla_\theta\mathcal L_{\mathrm{DPO}}
=-\beta\,\mathbb E\left[
\sigma(-\Delta)
\left(
\nabla_\theta\log\pi_\theta(y_w\mid x)
-\nabla_\theta\log\pi_\theta(y_l\mid x)
\right)
\right].
\]

梯度会提高 chosen 的对数概率、降低 rejected 的对数概率；权重 \(\sigma(-\Delta)\) 在模型把当前偏好判错时较大，在已经拉开差距时趋近于零。这种“按错误程度加权”的对比更新，是 DPO 能直接从偏好对学习的核心。

## 为什么不需要奖励模型和在线采样

DPO 的突破不在于“没有奖励”，而在于**重参数化**：奖励不再是一个独立训练的网络，而是由策略与参考策略的比值隐式定义。训练数据是固定的三元组集合 \(\mathcal D\)，每一步只需对 chosen 和 rejected 做前向计算，不需要从当前策略采样回复，不需要训练 critic，也不需要 PPO 的重要性比率和 GAE。配分函数 \(Z(x)\) 在偏好差中消去，因此也无需估计不可计算的归一化常数。

| 维度 | RLHF / PPO | DPO |
| --- | --- | --- |
| 优化对象 | 显式奖励模型 + actor + critic | 仅策略（外加冻结的参考模型） |
| 数据使用 | 偏好对训练 RM，在线采样训练策略 | 直接在固定偏好对上训练 |
| 反馈来源 | 在线 rollout 可探索新回复 | 离线数据，无在线探索 |
| 主要成本 | RM 训练、采样、critic 显存与调参 | 两次前向（策略/参考）与偏好数据标注 |
| 典型风险 | 奖励黑客、训练不稳定、工程复杂 | 分布偏移、过拟合偏好数据、数据偏差 |

与 PPO 相比，DPO 更接近一个稳定的分类/排序问题，复现成本低；但它也失去了在线探索能力，无法主动发现数据分布外的高质量回答。关于 PPO 的细节见 [/posts/post-training-rlhf-ppo/](/posts/post-training-rlhf-ppo/)，关于在线可验证奖励的方法见 [/posts/post-training-grpo/](/posts/post-training-grpo/)。

## PyTorch 实现

实现时最常见的错误是对 prompt、角色标记和 padding 也计算了 log 概率。通常把 prompt 与回复拼成一条序列，将 prompt、system、模板控制符和 padding 的 label 设为 -100，只对 assistant 回复 token 求和。下面的 `completion_logprob` 利用因果语言模型的移位预测：位置 \(t\) 的 logits 预测 `input_ids[t+1]`，所以 label 也要相应右移一位。

```python
import torch
import torch.nn.functional as F

def completion_logprob(logits, labels):
    # logits: [B, T, V]；labels: [B, T]，非回复位置为 -100
    logits = logits[:, :-1, :]          # 预测下一个 token
    labels = labels[:, 1:]              # 与移位后的 logits 对齐
    mask = labels.ne(-100)              # 只统计回复 token
    safe_labels = labels.masked_fill(~mask, 0)
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask).sum(dim=-1)

def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):
    # 四个入参均为 [B]，是 chosen/rejected 回复的序列 log 概率之和
    reward_w = beta * (pi_w - ref_w)
    reward_l = beta * (pi_l - ref_l)
    margin = reward_w - reward_l
    loss = -F.logsigmoid(margin).mean()
    return loss, margin.detach()

# 参考模型冻结，且不需要梯度
# with torch.no_grad():
#     ref_w = completion_logprob(ref_model(**batch_w).logits, batch_w["labels"])
#     ref_l = completion_logprob(ref_model(**batch_l).logits, batch_l["labels"])
#
# loss, margin = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1)
# loss.backward()
```

实际训练时要让 chosen 与 rejected 使用各自的 attention mask 和相同 max length 处理；如果参考模型的 log 概率不随策略变化，可以预先计算并缓存，从而省去训练时的参考模型前向显存。也可以把 chosen/rejected 拼进同一个 batch，但必须确保 mask 与 label 移位严格对应。TRL 的 `DPOTrainer` 已经封装了这些细节，适合直接使用；自己实现时建议先在小 batch 上核对逐 token log 概率与 `labels` 的对应关系。

## β 的作用

\(\beta\) 来自 KL 正则化目标，是 DPO 最重要的超参数。从目标函数看，\(\beta\) 越大，策略偏离参考模型的代价越高，隐式奖励对对数比的变化也越敏感；在 DPO 损失中，\(\beta\) 同时缩放两个对数比之差，相当于偏好 logit 的温度。原论文通常使用 \(\beta=0.1\)，TRL 文档给出的常见范围约为 0.1 到 0.5。实践中需要结合验证集、数据噪声和期望的策略偏移调节：\(\beta\) 过小会使偏好项的信号变弱、参考约束不足，策略更容易追逐数据中的表层差异；\(\beta\) 过大则可能让模型过于保守，偏好拟合不充分。它与学习率、数据规模共同决定最终偏离程度，不能脱离整体配置单独判断。

## 局限与常见误解

DPO 的简洁性有代价，使用时需要清楚以下限制：

- **离线数据与分布偏移**：训练只看到固定的偏好对，没有在线探索。当策略偏离数据生成分布后，隐式奖励在未见回复上的外推可能失真；数据中未出现的缺点也无法被主动纠正。
- **对数据质量敏感**：标注噪声、平局、位置偏差、长度偏好以及“两个回答都不好”的样本都会直接影响优化方向。DPO 可能学到与偏好相关但并非因果的表层特征，例如更长、更礼貌或格式更花哨。清洗数据、控制长度变量和做配对平衡往往比调参更重要。
- **并非显式奖励最大化**：DPO 不训练可解释、可独立验证的奖励模型；隐式奖励依赖参考策略，且只适合比较。训练中可能出现 chosen 与 rejected 的对数概率同时下降、而差值改善的现象，因此监控回复长度、重复率和生成质量很必要。
- **参考模型开销**：前向需要策略与参考两个模型；虽然可以缓存参考对数概率，但显存和实现复杂度仍高于普通 SFT。
- **能力边界**：对于数学、代码等有可验证奖励、需要在线探索或多步推理的任务，DPO 无法替代带 rollout 的强化学习；对于开放式偏好对齐，它是高效且稳定的基线，但不是所有场景的最优解。

更多后训练与对齐文章见 [/topics/post-training/](/topics/post-training/)，推理部署相关话题见 [/topics/inference-deployment/](/topics/inference-deployment/)。

## 参考资料

1. Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
2. Long Ouyang, Jeff Wu, Xu Jiang, et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
3. Paul F. Christiano, Jan Leike, Tom B. Brown, et al. *Deep Reinforcement Learning from Human Preferences*. NeurIPS 2017. [arXiv:1706.03741](https://arxiv.org/abs/1706.03741)
4. Nisan Stiennon, Long Ouyang, Jeffrey Wu, et al. *Learning to summarize from human feedback*. NeurIPS 2020. [arXiv:2009.01325](https://arxiv.org/abs/2009.01325)
5. Hugging Face. *DPO Trainer*. TRL documentation. [https://huggingface.co/docs/trl/dpo_trainer](https://huggingface.co/docs/trl/dpo_trainer)
