---
title: "后训练与 SFT：指令微调、Chat Template 与对齐概览"
date: 2026-12-31T18:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "系统梳理后训练的第一站：SFT 与指令微调的目标、数据形式、Chat Template 序列化、多轮对话拼接与 assistant-only loss masking，并给出对齐流程全景。"
summary: "SFT 把预训练语言模型变成会遵循指令的助手。本文解释预训练与后训练的差异，拆解 Chat Template、特殊 token、多轮格式化和 loss masking，并用可运行代码展示如何只对 assistant 回复计算损失。"
categories: ["Post-training"]
tags: ["SFT", "指令微调", "Chat Template", "对齐"]
series: ["后训练与对齐"]
weight: 10
ShowToc: true
math: true
---

预训练（Pretraining）让模型从海量文本中学习通用的语言与知识表示，但它本质上仍是条件下一词元预测器，并不会天然地“听懂”指令、遵守格式或拒绝有害请求。后训练（Post-training）负责把这些基础能力塑造成可用的助手行为。本文从后训练的第一站——监督微调（SFT）与指令微调讲起，解释 Chat Template 与 loss masking 这些看似工程细节、实则决定训练成败的环节，最后给出对齐流程的整体图景。

## Pretraining 与 Post-training 的分工

二者最核心的差别在于优化目标：预训练最小化大规模无标注文本上的下一词元交叉熵，目标是获得通用的语言、知识与推理底座；后训练在预训练模型之上优化“行为”，让输出符合指令、对话规范与人类偏好。数据上，预训练依赖万亿级 token 的网页、书籍、代码等自监督语料；后训练使用规模小得多但质量要求极高的数据，包括人工或模型生成的指令-回复对、多轮对话、偏好比较、带可验证答案的推理题等。

| 维度 | Pretraining | Post-training |
| --- | --- | --- |
| 目标 | 学习通用语言与知识表示 | 塑造指令遵循、对话与偏好行为 |
| 数据 | 海量无标注文本，下一词元预测 | 指令-回复、多轮对话、偏好对、可验证任务 |
| 算力 | 极高，通常占主要训练预算 | 相对较小，但 RL 采样与人工标注成本可观 |
| 产出 | 基础模型（base model） | 指令/对话模型、奖励模型、领域适配器等 |

两者并非泾渭分明：继续预训练、中期训练（mid-training）、长上下文扩展和合成数据训练常处于交界地带。但从工程视角看，后训练的数据更“精”、目标更贴近最终交互形态，且往往迭代更快、更依赖评测体系。关于预训练阶段，可参考 [/topics/llm-training/](/topics/llm-training/)。

## SFT 与 Instruction Tuning

监督微调（Supervised Fine-Tuning，SFT）是在预训练模型上，用带标签的输入-输出数据继续做监督学习。若这些数据主要是“指令 → 期望回复”的样例，这一过程就叫指令微调（Instruction Tuning）。因此指令微调是 SFT 的一种典型形式，而 SFT 还可以覆盖领域知识问答、工具调用、代码补全、思维链蒸馏等更广的场景。Wei 等人提出的 FLAN 表明，在大量任务上做指令微调后，模型对未见过任务的零样本泛化能力会明显提升，这使指令微调成为对齐流程的标配起点。

形式上，给定提示词 token 序列 \(x=(x_1,\dots,x_m)\) 与目标回复 \(y=(y_1,\dots,y_n)\)，SFT 优化

\[
\mathcal{L}_{\mathrm{SFT}}(\theta)=-\sum_{t=1}^{n}\log \pi_\theta\left(y_t\mid x,y_{<t}\right).
\]

这里 \(\theta\) 是模型参数，\(\pi_\theta\) 是语言模型分布。实践中，\(x\) 里可以包含 system 指令、用户多轮输入以及模板控制符；关键是损失只在需要模型学习的 assistant token 上计算，而不是把所有 token 一视同仁。常见数据形态有三种：单轮指令-回复对、带 system 的多轮消息列表，以及包含工具调用或推理过程的结构化样本。数据质量、多样性与难度分布往往比单纯增加条数更重要。

## Chat Template：把消息列表变成 token 序列

原始预训练语料是连续文本，而对话是带角色的结构化消息。Chat Template 的职责就是把消息列表（例如 system、user、assistant 的交替序列）确定性地渲染成一段字符串，再交给 tokenizer。它规定了：角色标记如何书写、消息边界用什么特殊 token、是否插入 BOS、每条消息末尾是否放 EOS 或换行、以及推理时如何追加 assistant 的起始提示。

以常见的 ChatML 风格为例，渲染结果可能如下（具体 token 必须与 tokenizer 词表一致）：

```text
<|im_start|>system
你是一个简洁的助手。<|im_end|>
<|im_start|>user
用一句话解释梯度裁剪。<|im_end|>
<|im_start|>assistant
梯度裁剪限制反向传播中梯度的范数，避免单步更新过大。<|im_end|>
```

这里有三个容易踩坑的点。第一，特殊 token 必须作为单个 token 存在于词表中；如果模型没有定义相应 token，直接拼接字符串只会被切碎成普通子词，模板语义就丢失了。第二，训练与推理必须使用同一个模板，并且推理时的生成提示要与训练时的 assistant 起始位置对齐。第三，EOS 或回合结束 token 不能被 mask 掉，否则模型学不会在合适位置停止，生成时容易一路续写到最大长度。

Hugging Face 的 `tokenizer.apply_chat_template` 会读取 tokenizer 自带的对话模板，避免手工拼接造成不一致。对于多轮对话，模板会把完整历史依次展开，使第 \(k\) 轮 assistant 的回复条件于 system、此前所有 user 与 assistant 轮次。训练时可以选择监督所有 assistant 轮次，也可以只监督最后一轮；若只监督最后一轮，前面的 assistant 内容也必须从损失中 mask 掉，否则模型会被要求“预测历史回复”。

## Loss Masking 与代码示例

自回归语言模型的交叉熵会为每个位置计算损失。SFT 通常只希望模型学会生成 assistant 的内容，因此把 system、user、角色标记、模板分隔符和 padding 的 label 设为 -100，PyTorch 的 `CrossEntropyLoss` 默认会忽略该值。assistant 回复的 token（包括结束 token）保留原 token id。若聊天模板包含 `{% generation %}` 一类标记，可以直接传 `return_assistant_tokens_mask=True`，从返回结果的 `assistant_masks` 字段读取掩码；许多模板（例如 Qwen2.5 系列）没有这些标记，此时需要按模板前缀手工对齐。下面的代码对任意前缀一致的模板都适用，并且能标记多轮对话中的全部 assistant 回复。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)

messages = [
    {"role": "system", "content": "你是一个简洁的助手。"},
    {"role": "user", "content": "用一句话解释梯度裁剪。"},
    {"role": "assistant", "content": "梯度裁剪限制梯度范数，避免单步更新过大。"},
]

def encode_with_labels(tokenizer, messages):
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    labels = [-100] * len(input_ids)
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix_ids = tokenizer.apply_chat_template(
            messages[:i], tokenize=True, add_generation_prompt=True
        )
        through_ids = tokenizer.apply_chat_template(
            messages[:i + 1], tokenize=True, add_generation_prompt=False
        )
        # 前缀一致：assistant 头部已存在于 prefix_ids 中
        assert through_ids[: len(prefix_ids)] == prefix_ids
        assert input_ids[: len(through_ids)] == through_ids
        start, end = len(prefix_ids), len(through_ids)
        labels[start:end] = through_ids[start:end]
    return input_ids, labels

input_ids, labels = encode_with_labels(tokenizer, messages)
batch = {
    "input_ids": torch.tensor([input_ids]),
    "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long),
    "labels": torch.tensor([labels]),
}
loss = model(**batch).loss
loss.backward()
```

这段代码假设聊天模板在追加消息时保持已有 token 前缀不变，并用断言检查这一点；绝大多数标准模板满足该性质。训练时还应处理截断：优先截断过长的历史或 prompt，避免把回复末尾与 EOS 截掉；同时确保 padding token 的 label 为 -100。显存不足时，可结合 [/posts/post-training-lora-peft/](/posts/post-training-lora-peft/) 中的参数高效微调方法。

## 对齐的整体图景

SFT 解决了“会不会按格式回答”，但无法仅凭模仿学会“在两个都不错的回答中哪个更好”。完整的对齐流水线通常是：先做 SFT 获得可用的初始策略，再用偏好数据做优化，最后进行系统评估。偏好优化有三条常见路线：一是训练奖励模型并用 PPO 做 RLHF，见 [/posts/post-training-rlhf-ppo/](/posts/post-training-rlhf-ppo/)；二是用 DPO 直接在偏好对上优化策略，见 [/posts/post-training-dpo/](/posts/post-training-dpo/)；三是在数学、代码等可验证任务上用 GRPO 等组相对策略优化方法，见 [/posts/post-training-grpo/](/posts/post-training-grpo/)。

评估不能只看训练损失。应同时检查指令遵循、事实性、安全性、格式稳定性、长度偏差，以及对基座通用能力的回归；离线指标与在线 A/B、人机对比应互相补充。SFT 的局限也很明确：它只能模仿数据分布，无法直接从负反馈中学习，对标注噪声和分布外指令敏感，而且多轮对话中的错误会累积。因此 SFT 是必要的冷启动，却通常不是后训练的终点。更多主题文章可浏览 [/topics/post-training/](/topics/post-training/)。

## 参考资料

1. Long Ouyang, Jeff Wu, Xu Jiang, et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
2. Jason Wei, Maarten Bosma, Vincent Y. Zhao, et al. *Finetuned Language Models Are Zero-Shot Learners*. ICLR 2022. [arXiv:2109.01652](https://arxiv.org/abs/2109.01652)
3. Hugging Face. *Chat Templates*. Transformers documentation. [https://huggingface.co/docs/transformers/chat_templating](https://huggingface.co/docs/transformers/chat_templating)
4. Hugging Face. *SFT Trainer*. TRL documentation. [https://huggingface.co/docs/trl/sft_trainer](https://huggingface.co/docs/trl/sft_trainer)
5. Hugging Face. *TRL: Transformer Reinforcement Learning*. Official repository. [https://github.com/huggingface/trl](https://github.com/huggingface/trl)
