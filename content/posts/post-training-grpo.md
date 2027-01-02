---
title: "GRPO：组相对策略优化"
date: 2027-01-01T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "解析 GRPO 如何用同一 prompt 的组内奖励标准化替代 PPO 的 critic，推导带裁剪与 KL 项的目标函数，并讨论规则奖励、DeepSeekMath/DeepSeek-R1 实践及组大小、方差与奖励黑客等局限。"
summary: "GRPO 对同一提示词采样一组回复，用组内均值和标准差归一化得到相对优势，从而省去与策略同规模的价值网络。本文给出 GRPO 的目标函数、PyTorch 实现、奖励设计方法与局限性分析。"
categories: ["Post-training"]
tags: ["GRPO", "强化学习", "DeepSeekMath", "推理模型"]
series: ["后训练与对齐"]
weight: 40
ShowToc: true
math: true
---

在语言模型的强化学习后训练中，PPO 长期是默认选择，但它需要额外训练一个与策略同规模的价值网络（critic）来估计基线。对于数学、代码、逻辑推理等任务，奖励往往只在最终答案出现，token 级价值估计既困难又昂贵。GRPO（Group Relative Policy Optimization，组相对策略优化）由 DeepSeekMath 提出：对同一个提示词采样一组回复，用组内奖励的相对位置构造优势，不再需要 critic。本文推导 GRPO 的目标与实现，并讨论它在 DeepSeekMath、DeepSeek-R1 中的应用及边界。PPO 基础见 [/posts/post-training-rlhf-ppo/](/posts/post-training-rlhf-ppo/)，离线偏好方法见 [/posts/post-training-dpo/](/posts/post-training-dpo/)。

## 为什么需要 GRPO：PPO 的 Critic 成本

在标准的 LLM PPO 中，训练系统通常同时维护四个组件：策略模型 \(\pi_\theta\)、价值模型 \(V_\psi\)、奖励模型 \(r_\phi\) 和冻结的参考模型 \(\pi_{\mathrm{ref}}\)。其中 critic 通常与策略同规模，需要为每个状态估计未来回报，并用 GAE 计算优势。这会带来三重负担：显存上多一份模型及其优化器状态；计算上多一次前向与反向；算法上要调价值损失系数、GAE 的 \(\lambda\)、折扣因子等超参数，而且价值回归本身可能不稳定。

在长链推理任务中，问题更突出。一个答案可能包含数千个 token，但奖励只在最后给出“正确/错误”或一个标量分数。critic 要从稀疏的终端信号中学习每个中间步骤的价值，方差很大；一旦价值估计偏差，优势就会系统性地失真。GRPO 的出发点是：既然同一提示词可以采样多个回复，那么这些回复的平均奖励就能充当基线，组内相对高低就足以判断哪个回复更好。

## 组相对优势

对提示词 \(x\)，令旧策略 \(\pi_{\theta_{\mathrm{old}}}\) 采样 \(G\) 个完整回复

\[
o_i=(o_{i,1},\dots,o_{i,|o_i|}),\qquad i=1,\dots,G,
\]

并用奖励函数（规则验证器或奖励模型）给每个回复打分，得到标量奖励 \(r_i=R(x,o_i)\)。计算组内均值和标准差：

\[
\bar r=\frac{1}{G}\sum_{j=1}^{G}r_j,
\qquad
\sigma_r=\sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j-\bar r)^2}.
\]

然后把第 \(i\) 个回复中所有 token 的优势设为同一个组内标准化值：

\[
\hat A_{i,t}
=\frac{r_i-\bar r}{\sigma_r+\varepsilon}
=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)}
\quad(\text{实现中分母加一个小常数 }\varepsilon\text{ 防止除零}).
\]

这里 \(t=1,\dots,|o_i|\)。直观上，高于组均值的回复获得正优势，低于组均值的回复获得负优势；除以标准差让优势无量纲，跨提示词、跨奖励尺度更稳定。相比 PPO 用 critic 预测绝对价值，组均值是一个无参数、低偏差但高方差的基线，而组内标准化进一步放大了“相对好坏”的信号。

实现时有几个细节值得注意。第一，\(G=1\) 时无法定义组内相对优势；若所有回复奖励相同，分子为零，优势也为零，该组不产生有效梯度。第二，总体标准差（除以 \(G\)）与样本标准差（除以 \(G-1\)）会带来细微差异，不同框架的选择并不完全一致，且 \(\varepsilon\) 的放置方式会影响小方差组的优势幅度。第三，优势是序列级广播到每个 token 的，这意味着所有 token 共享同一个信用分配；对于包含大量无效探索的长推理，这种粗粒度信用分配可能引入噪声。第四，组内奖励的方差决定了学习信号：太容易的提示词（全对）或太难的提示词（全错）都没有梯度，训练会自然集中在“有一定区分度”的样本上。

## GRPO 的目标函数

设当前策略与旧策略在位置 \(t\) 的重要性比率为

\[
\rho_{i,t}(\theta)
=\frac{\pi_\theta(o_{i,t}\mid x,o_{i,<t})}
{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid x,o_{i,<t})}.
\]

DeepSeekMath 给出的 GRPO 目标（最大化形式）为

\[
\mathcal J_{\mathrm{GRPO}}(\theta)
=\mathbb E\left[
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}
\left(
\min\left[
\rho_{i,t}\hat A_{i,t},\,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t}
\right]
-\beta\,\mathbb D_{\mathrm{KL}}^{(i,t)}
\right)
\right],
\]

期望对提示词 \(x\sim\mathcal D\) 以及由 \(\pi_{\theta_{\mathrm{old}}}\) 采样的组内回复取。KL 项通常采用逐 token 的非负估计器：

\[
\mathbb D_{\mathrm{KL}}^{(i,t)}
=\frac{\pi_{\mathrm{ref}}(o_{i,t}\mid s_{i,t})}
{\pi_\theta(o_{i,t}\mid s_{i,t})}
-\log\frac{\pi_{\mathrm{ref}}(o_{i,t}\mid s_{i,t})}
{\pi_\theta(o_{i,t}\mid s_{i,t})}
-1,
\]

其中 \(s_{i,t}=(x,o_{i,<t})\)。若 token 从当前策略采样，该式是 \(\mathbb D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})\) 的无偏估计且恒非负；但 GRPO 的样本来自旧策略，且比率被裁剪，因此它只是一个近似正则项。训练时最小化 \(-\mathcal J_{\mathrm{GRPO}}\)。整个目标没有价值网络、价值损失或 GAE，只有策略的裁剪代理目标与 KL 项。论文的归一化方式是先对每个回复按其长度平均，再在组内平均；工程实现中也常见按全部有效 token 平均的简化版本，后者会让长回复获得更高权重。

## 简化 PyTorch 实现

下面的代码展示 GRPO 的核心计算：先对一组奖励做标准化，再对每个 token 计算裁剪代理损失与 KL 估计。它省略了采样、padding、mask 对齐和多轮更新等工程细节。

```python
import torch

def group_advantages(rewards, eps=1e-6):
    # rewards: [G]，同一个 prompt 的 G 个标量奖励
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    return (rewards - mean) / (std + eps)

def grpo_loss(new_logp, old_logp, ref_logp, adv, mask,
              clip_eps=0.2, beta=0.04):
    # new/old/ref_logp 与 mask: [G, T]；adv: [G]
    # old_logp、ref_logp 与 adv 都应 detach；mask 仅覆盖回复 token
    ratio = torch.exp(new_logp - old_logp)
    a = adv.unsqueeze(-1)                       # [G, 1] -> 广播到 [G, T]
    surrogate = torch.minimum(
        ratio * a,
        ratio.clamp(1 - clip_eps, 1 + clip_eps) * a,
    )
    # k3 估计：r - 1 - log r，其中 r = pi_ref / pi_theta
    log_r = ref_logp - new_logp
    kl = torch.exp(log_r) - log_r - 1.0
    per_token = -surrogate + beta * kl
    return (per_token * mask).sum() / mask.sum().clamp_min(1)

# 训练循环示意：
# rewards = torch.tensor([R(x, o) for o in outputs], device=device)  # [G]
# adv = group_advantages(rewards)
# new_logp = recompute_logp(policy, prompt_ids, outputs)             # 需梯度
# old_logp = recompute_logp(old_policy, prompt_ids, outputs).detach()
# ref_logp = recompute_logp(ref_model, prompt_ids, outputs).detach()
# loss = grpo_loss(new_logp, old_logp, ref_logp, adv, completion_mask)
# loss.backward()
```

如果采用论文的“先按长度平均，再在组内平均”归一化，需要把 `per_token * mask` 先除以每个回复的长度再求和，而不是像上面那样除以全组 token 数。两种写法在长度差异大时会产生不同的梯度权重，复现实验时要明确说明。

## 真实模型中的应用

DeepSeekMath（Shao 等人，2024）提出了 GRPO，并在数学推理的强化学习训练中使用它，核心目标就是去掉与策略同规模的价值模型、降低大规模 RL 的显存和工程门槛。DeepSeek-R1（DeepSeek-AI，2025）进一步展示了这条路线在推理模型上的潜力：DeepSeek-R1-Zero 仅通过强化学习（不经过监督微调冷启动）就能从基座模型激发出长链推理行为；完整的 DeepSeek-R1 管线则包含冷启动 SFT、面向推理的 RL、拒绝采样生成 SFT 数据以及通用任务 RL 等阶段，其中推理 RL 使用了 GRPO 风格的组相对优化。R1 的实践还强调，在数学、代码等有可验证答案的任务上，规则奖励比复杂的过程奖励模型更易扩展、更不容易被利用。具体细节应以原论文和官方发布为准，不同阶段的奖励配置和 KL 设置并不完全相同。

## 奖励设计：规则奖励与可验证奖励

GRPO 本身只要求“每个回复有一个标量奖励”，因此奖励函数才是决定效果的核心。常见选择有三类：

- **规则奖励与可验证奖励**：数学答案精确匹配或符号验证、代码通过单元测试、格式检查（例如把推理过程放在指定标签内）、答案提取失败惩罚等。优点是客观、可扩展、无需训练奖励模型，能抵抗人类偏好模型常见的谄媚和长度偏差；缺点是需要可信的答案提取器、执行沙箱和测试集，而且只适用于有 ground truth 的任务。
- **学到的结果奖励模型**：用偏好数据训练 RM，为开放域回复打分。它更通用，可以评估有用性、安全性和风格，但会引入奖励黑客风险，且 RM 的分布外误差会被策略放大。
- **过程奖励模型（PRM）**：对中间推理步骤逐步打分，提供更密集的信用分配，缓解终端奖励的稀疏性。但过程标注昂贵，且策略容易学会迎合步骤打分器的表面特征；推理步骤的“看起来合理但实际错误”也难被可靠识别。

规则奖励并非没有漏洞。模型可能学会只输出最终答案而不展示推理、猜测常见答案、利用格式规则刷分，或者针对单元测试的弱点过拟合。需要把答案提取与格式奖励解耦、限制奖励上限、保留未见测试集，并对生成内容做长度、重复和异常模式监控。DeepSeek-R1 的经验也表明，规则奖励适合结果可验证的任务，而开放域的通用能力仍需要奖励模型或其他监督信号。

## 与 PPO、DPO 的对比及局限

| 方法 | 是否需要 critic | 数据方式 | 优势信号 | 典型场景 |
| --- | --- | --- | --- | --- |
| PPO | 是 | 在线 rollout | critic + GAE | 开放域偏好 RLHF |
| DPO | 否 | 离线偏好对 | 隐式奖励差 | 固定偏好数据对齐 |
| GRPO | 否 | 在线组采样 | 组内标准化奖励 | 可验证推理、规则奖励 |

与 PPO 相比，GRPO 省掉了 critic，但需要为每个提示词采样 \(G\) 个回复，采样成本随 \(G\) 线性增长；与 DPO 相比，GRPO 保留了在线探索和结果验证能力，但依赖可重复执行的奖励函数，不能只靠一对离线偏好样本训练。它的主要局限包括：

1. **组大小与方差权衡**：\(G\) 太小，均值和标准差的估计噪声大，优势不稳定；\(G\) 太大，rollout 与训练开销显著增加。所有奖励相同或方差极小时，组内信号消失，批量中可能大量样本没有有效梯度。
2. **粗粒度的信用分配**：序列级优势广播到所有 token，无法区分关键推理步骤和无关赘词；长回复中这种偏差更明显。虽然长度归一化可以缓解，但也会改变不同长度回复的相对权重。
3. **奖励黑客与规则依赖**：规则奖励并非绝对安全，模型会利用解析器、测试集和格式规则的漏洞；开放任务若依赖 RM，仍会继承 RLHF 的奖励黑客问题。
4. **训练稳定性与成本**：虽然省掉 critic，仍要维护策略、参考模型和奖励模型/验证器，需要处理重要性比率、裁剪、KL 系数、学习率、生成长度和批内分组；在线 RL 的工程复杂度并未消失。
5. **适用边界**：GRPO 不是 PPO 与 DPO 的通用替代品。没有可验证奖励、也没有可靠奖励模型时，组相对优势无从谈起；需要细粒度价值估计或离线偏好数据充足时，PPO 与 DPO 仍有各自优势。

更多后训练文章可浏览 [/topics/post-training/](/topics/post-training/)，强化学习与推理部署的交叉问题见 [/topics/inference-deployment/](/topics/inference-deployment/)。

## 参考资料

1. Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
2. DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. 2025. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
3. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. *Proximal Policy Optimization Algorithms*. 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
4. Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
5. Long Ouyang, Jeff Wu, Xu Jiang, et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
