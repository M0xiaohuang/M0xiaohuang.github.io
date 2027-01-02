---
title: "Preference Data、Reward Model 与 RLHF/PPO"
date: 2027-01-01T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "从偏好对、Bradley-Terry 奖励模型到 KL 正则化目标和 PPO 裁剪目标，完整拆解经典 RLHF 三阶段流程、KL 估计陷阱与 InstructGPT 的实践局限。"
summary: "RLHF 用人类偏好训练奖励模型，再用 PPO 优化语言模型。本文推导 Bradley-Terry 损失与 KL 正则化目标，解释 PPO 的 clip、advantage、critic 与 GAE，并讨论奖励黑客、训练不稳定和算力成本。"
categories: ["Post-training"]
tags: ["RLHF", "PPO", "Reward Model", "偏好学习"]
series: ["后训练与对齐"]
weight: 20
ShowToc: true
math: true
---

监督微调（SFT）让模型学会模仿示范回答，但当两个回答都语法正确、信息量相近而风格或取舍不同时，示范数据很难表达“哪个更好”。基于人类反馈的强化学习（RLHF）把这种偏好变成可优化的信号：先训练奖励模型，再用强化学习调整策略。本文沿着偏好数据、奖励模型、RLHF 目标与 PPO 更新的顺序拆解经典流水线，并讨论它在 InstructGPT 等系统中的实践与代价。SFT 基础可先阅读 [/posts/post-training-sft-instruction-chat/](/posts/post-training-sft-instruction-chat/)。

## Preference Data：chosen/rejected 对

一条偏好样本通常写成三元组 \((x,y_w,y_l)\)：\(x\) 是提示词，\(y_w\) 是人类（或标注器）更偏好的回答（chosen），\(y_l\) 是较差的回答（rejected）。收集时，通常让同一个提示词经过 SFT 模型、不同温度或不同检查点，产生多条候选，再由标注员排序或成对比较；也可以利用用户反馈、模型评审或可验证信号构造偏好。关键在于提示词要覆盖真实使用分布，候选之间要有足够差异，同时不能差距过大以至于奖励模型学不到细粒度区别。tie（平局）、长度偏好、事实错误与标注员分歧都需要在规范和数据清洗中处理，因为奖励模型会忠实地学习这些偏差。

## Reward Model 与 Bradley-Terry

奖励模型（Reward Model，RM）是一个参数为 \(\phi\) 的标量函数 \(r_\phi(x,y)\in\mathbb R\)。工程上通常从 SFT 模型初始化，取最后一个 token 的隐藏状态 \(h_T\in\mathbb R^d\)，接一个线性头 \(w\in\mathbb R^d\) 输出奖励，即 \(r_\phi(x,y)=w^\top h_T\)（也可以使用池化表示或专门的分类头）。

假设给定提示词 \(x\)，两个回答的偏好概率只取决于奖励差，并服从 Bradley-Terry 模型：

\[
P_\phi(y_w\succ y_l\mid x)
=\frac{\exp r_\phi(x,y_w)}
{\exp r_\phi(x,y_w)+\exp r_\phi(x,y_l)}
=\sigma\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right),
\]

其中 \(\sigma(z)=1/(1+e^{-z})\) 是 sigmoid 函数。对偏好数据集 \(\mathcal D_{\mathrm{pref}}\) 做最大似然，等价于最小化二元交叉熵：

\[
\mathcal L_{\mathrm{RM}}(\phi)
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D_{\mathrm{pref}}}
\left[\log\sigma\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right)\right].
\]

注意该损失只约束奖励差：对任意只依赖 \(x\) 的函数 \(c(x)\)，令 \(r'_\phi(x,y)=r_\phi(x,y)+c(x)\)，所有偏好概率都不变。因此奖励的绝对零点不可辨识，只有同一提示词内的相对大小有意义。这也意味着 RM 对分布外答案、长度异常和微小措辞变化可能给出不可靠分数，后续策略一旦找到高分漏洞，就会发生奖励黑客（reward hacking）。

## 三阶段流程与 RLHF 目标

经典 RLHF 包含三个阶段：

1. **SFT**：在示范数据上微调预训练模型，得到初始策略 \(\pi_{\mathrm{SFT}}\)。
2. **奖励建模**：用偏好对训练 \(r_\phi\)，并固定为后续优化的打分器。
3. **RL 优化**：以 \(r_\phi\) 为奖励，用 PPO 更新策略 \(\pi_\theta\)，同时用 KL 惩罚约束它不要偏离参考策略 \(\pi_{\mathrm{ref}}\)（通常就是冻结的 SFT 模型）。

第三阶段的目标可写为

\[
\max_{\pi_\theta}\;
\mathbb E_{x\sim\mathcal D}\,
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}
\left[
r_\phi(x,y)
-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
\right],
\]

其中 \(\beta\ge 0\) 控制 KL 正则强度，\(\mathcal D\) 是提示词分布。若把第二项写成期望形式，就是

\[
\beta\,\mathbb D_{\mathrm{KL}}
\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right)
=\beta\,\mathbb E_{y\sim\pi_\theta}
\left[\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right].
\]

KL 项有三重作用：限制策略分布漂移，保留语言流畅性和多样性，并降低策略利用 RM 分布外漏洞的倾向。但它不是万能保险：\(\beta\) 太小，策略会激进地追逐 RM 的高分；\(\beta\) 太大，策略几乎不动，学不到偏好。Hugging Face 的 TRL、OpenRLHF 等框架都把这个权衡作为核心超参数暴露给使用者。

## PPO 的核心机制

把文本生成看作马尔可夫决策过程：时刻 \(t\) 的状态是 \(s_t=(x,y_{<t})\)，动作是当前 token \(y_t\)，策略为 \(\pi_\theta(y_t\mid s_t)\)。PPO 先由旧策略 \(\pi_{\theta_{\mathrm{old}}}\) 采样轨迹，再构造重要性比率

\[
\rho_t(\theta)
=\frac{\pi_\theta(y_t\mid s_t)}
{\pi_{\theta_{\mathrm{old}}}(y_t\mid s_t)}
=\exp\left(\log\pi_\theta(y_t\mid s_t)-\log\pi_{\theta_{\mathrm{old}}}(y_t\mid s_t)\right).
\]

设 \(\hat A_t\) 是时刻 \(t\) 的优势估计，PPO 的裁剪代理目标（clipped surrogate objective）为

\[
L^{\mathrm{CLIP}}(\theta)
=\mathbb E_t\left[
\min\left(
\rho_t(\theta)\hat A_t,\,
\operatorname{clip}\left(\rho_t(\theta),1-\epsilon,1+\epsilon\right)\hat A_t
\right)
\right],
\]

训练时最大化 \(L^{\mathrm{CLIP}}\)，等价于最小化其负值。直观上，当优势为正时，提高该 token 概率的收益在比率超过 \(1+\epsilon\) 后被截断；优势为负时，降低概率的收益在比率低于 \(1-\epsilon\) 后被截断。这样既允许一定幅度的策略改进，又避免一次更新走得太远。

优势通常由价值网络（critic）\(V_\psi(s_t)\) 和广义优势估计（GAE）计算：

\[
\delta_t=r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t),
\qquad
\hat A_t=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l},
\]

其中 \(r_t\) 是时刻 \(t\) 的奖励，\(\gamma\in[0,1]\) 是折扣因子，\(\lambda\in[0,1]\) 平衡偏差与方差；LLM 的回合制生成中常取 \(\gamma=1\)。Critic 用回归目标 \(\hat R_t=\hat A_t+V_\psi(s_t)\) 做均方误差训练。实际 PPO 总损失还包含价值损失和可选的熵奖励，并对新旧策略的比率做数值稳定处理。

## KL 惩罚的实现与估计陷阱

在 LLM 中，RM 往往只在完整回复末尾给出一个标量奖励，而 KL 约束需要落到每个 token 上。常见做法是把逐 token 奖励写成

\[
r_t=-\beta\,\hat d_t+\mathbf 1[t=T]\cdot r_\phi(x,y),
\]

其中 \(\hat d_t\) 是 KL 的逐 token 估计，末项只在序列结束时加入。最朴素的估计器是

\[
\hat d_t^{(1)}
=\log\pi_\theta(y_t\mid s_t)-\log\pi_{\mathrm{ref}}(y_t\mid s_t),
\]

当 \(y_t\sim\pi_\theta\) 时它的期望正是 KL，因而无偏；但单个样本可正可负，方差较大。另一种常见形式是

\[
\hat d_t^{(3)}
=\frac{\pi_{\mathrm{ref}}(y_t\mid s_t)}{\pi_\theta(y_t\mid s_t)}
-1-\log\frac{\pi_{\mathrm{ref}}(y_t\mid s_t)}{\pi_\theta(y_t\mid s_t)},
\]

它是非负的，并且在 \(y_t\sim\pi_\theta\) 时同样无偏，方差通常更小。使用时要特别小心三点：第一，KL 的方向是 \(\pi_\theta\,\|\,\pi_{\mathrm{ref}}\)，分子分母写反会优化错误方向；第二，PPO 的轨迹来自旧策略，而不是当前策略，严格来说需要重要性修正；第三，clip 会改变梯度的有效目标。因此这些逐 token 量只是正则项或惩罚的估计，不应与序列级精确 KL 混为一谈。部分实现会根据目标 KL 动态调节 \(\beta\)，但具体策略因框架而异。

## InstructGPT 的实践

InstructGPT（Ouyang 等人，2022）把这一流程系统化：先用人工示范做 SFT，再收集成对比较训练 RM，最后用 PPO 优化策略；为了缓解对齐税（alignment tax，即在某些通用任务上性能回退），他们在 PPO 更新中混入预训练数据的梯度（PPO-ptx）。论文报告在人工评估中，1.3B 参数的 PPO 模型比 175B 的 GPT-3 更受偏好，说明对齐数据可以在较小模型上显著改善有用性。这一结果也常被误读为“小模型全面超过大模型”；它依赖特定提示分布与评估口径，不能外推为通用能力结论。

下面给出一个高度简化的 PyTorch 片段：奖励模型的 Bradley-Terry 损失、GAE 以及 PPO 策略损失（含 KL 估计）。省略了 mask、padding、value loss 与具体 rollout 工程。

```python
import torch
import torch.nn.functional as F

def rm_loss(r_chosen, r_rejected):
    # 两个张量形状均为 [B]，每个元素是一条完整回复的标量奖励
    return -F.logsigmoid(r_chosen - r_rejected).mean()

def gae(rewards, values, gamma=1.0, lam=0.95):
    # rewards, values: [T]；假设轨迹在 T 结束，不做 bootstrap
    adv = torch.zeros_like(rewards)
    running = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(rewards) else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    return adv, adv + values

def ppo_policy_loss(logp, old_logp, ref_logp, adv, beta=0.02, clip=0.2):
    # 四个对数概率与优势均为 [T]；old_logp 与 adv 应 detach
    ratio = torch.exp(logp - old_logp)
    surrogate = torch.minimum(
        ratio * adv,
        ratio.clamp(1 - clip, 1 + clip) * adv,
    )
    # k3 估计：r - 1 - log r，其中 r = pi_ref / pi_theta
    log_ratio = logp - ref_logp
    kl = torch.exp(-log_ratio) + log_ratio - 1.0
    return (-surrogate + beta * kl).mean()
```

这份代码只展示数学结构。真实训练中还要处理：从旧策略采样并与参考模型、奖励模型对齐长度；对 padding 与 prompt token 做 mask；把回归 value loss 和熵项加入总损失；对奖励做归一化或裁剪；以及定期同步旧策略。每一步的数值错误都会被 PPO 放大，因此小规模复现时建议先用短序列、固定随机种子和单位测试验证 loss。

## 局限与工程代价

RLHF/PPO 的主要问题可以归为四类。其一是**奖励黑客**：策略会放大 RM 的偏差，例如变得更啰嗦、更谄媚、更爱使用绝对化措辞，甚至编造支持性论据，而人类评估未必同步变好。其二是**训练不稳定**：actor、critic、reward model 和 reference model 四个组件相互耦合，学习率、裁剪范围、KL 系数、批次组成和序列长度都会影响收敛；长序列上的 credit assignment 和稀疏终端奖励使方差进一步上升。其三是**成本高**：在线 rollout 昂贵，critic 通常与策略同规模，显存和通信开销显著；奖励模型还需要额外标注与训练。其四是**度量困难**：人工偏好有噪声、长度偏差和群体差异，离线胜率与真实场景表现可能脱节。

这些局限催生了更轻量的替代路线：DPO 通过重参数化绕开显式 RM 与在线采样，见 [/posts/post-training-dpo/](/posts/post-training-dpo/)；GRPO 用组内相对奖励去掉 critic，适合可验证推理任务，见 [/posts/post-training-grpo/](/posts/post-training-grpo/)。它们并非全面取代 PPO，而是在数据形态、探索能力、稳定性和工程成本之间做不同取舍。更多后训练内容见 [/topics/post-training/](/topics/post-training/)。

## 参考资料

1. Paul F. Christiano, Jan Leike, Tom B. Brown, et al. *Deep Reinforcement Learning from Human Preferences*. NeurIPS 2017. [arXiv:1706.03741](https://arxiv.org/abs/1706.03741)
2. Long Ouyang, Jeff Wu, Xu Jiang, et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
3. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. *Proximal Policy Optimization Algorithms*. 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
4. Nisan Stiennon, Long Ouyang, Jeffrey Wu, et al. *Learning to summarize from human feedback*. NeurIPS 2020. [arXiv:2009.01325](https://arxiv.org/abs/2009.01325)
5. Hugging Face. *PPO Trainer*. TRL documentation. [https://huggingface.co/docs/trl/ppo_trainer](https://huggingface.co/docs/trl/ppo_trainer)
