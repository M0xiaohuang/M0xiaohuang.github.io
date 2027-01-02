---
title: "LLM Agent：Tool Calling、Planning 与 Memory"
date: 2027-01-01T22:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "系统解释 LLM Agent 的观察—思考—行动循环，Tool Calling 与 Function Calling 的协议和执行边界，ReAct、任务分解与搜索，短期/长期记忆，以及错误处理、安全与最小 Python 循环。"
summary: "系统解释 LLM Agent 的观察—思考—行动循环，Tool Calling 与 Function Calling 的协议和执行边界，ReAct、任务分解与搜索，短期/长期记忆，以及错误处理、安全与最小 Python 循环。"
categories: ["Advanced Topics"]
tags: ["LLM Agent", "Tool Calling", "ReAct", "Planning", "Agent Memory"]
series: ["高级专题"]
weight: 70
ShowToc: true
math: true
---

> 一个只会聊天的模型，输出的是文本；一个 Agent 则要在文本之外改变世界：查数据库、发邮件、改代码、运行测试。它把模型放进一个带工具、记忆和反馈的循环里，让模型不只是“回答”，而是“推进任务”。能力增强的同时，风险也从一个回答扩散到一连串真实动作。

## 1.  Agent 的定义与循环

LLM Agent 通常由四部分构成：一个语言模型作为决策核心，一组可调用的工具，一份保存在上下文或外部系统中的状态/记忆，以及一个控制循环。典型循环是：

1. **观察（Observe）**：读取用户目标、历史对话、工具返回结果和当前环境状态；
2. **思考（Reason）**：判断还缺什么信息、下一步做什么、是否需要调用工具；
3. **行动（Act）**：生成结构化工具调用，或给出最终回答；
4. **反馈（Feedback）**：运行时执行工具，把成功或失败的结果写回上下文，进入下一轮。

与单轮问答相比，Agent 的关键是**闭环**：它能根据中间结果改变计划，也能在工具报错后重试。但闭环也意味着错误会累积：一次错误的查询会污染后续推理，一次误删文件则无法靠“重新生成”挽回。因此，Agent 设计的一半是能力，另一半是边界。

## 2.  Tool Calling 与 Function Calling

### 2.1 模型输出意图，运行时负责执行

模型本身不应直接执行代码或访问网络。工具调用协议把“决定调用什么”和“实际执行”分开：运行时向模型提供工具清单，包括名称、自然语言描述和参数 JSON Schema；模型在需要时输出一个结构化的调用请求，例如工具名和参数 JSON；运行时校验参数、检查权限、执行函数，再把结果作为一条工具消息回填给模型。

```json
{
  "name": "search_orders",
  "description": "按客户编号和日期范围查询订单",
  "parameters": {
    "type": "object",
    "properties": {
      "customer_id": {"type": "string"},
      "limit": {"type": "integer", "minimum": 1, "maximum": 20}
    },
    "required": ["customer_id"]
  }
}
```

这与普通 prompt 的区别不只是“格式更整齐”。普通 prompt 让模型直接生成最终文本；工具调用让模型生成一个**可验证的中间决策**，由外部系统承担执行后果。于是系统可以做参数校验、超时控制、重试、幂等、审计和权限拦截。工具描述与 Schema 也是提示的一部分：名字含糊、参数定义不清，会让模型选错工具或编造参数。

### 2.2 工具使用可以被训练

Toolformer 展示了另一种思路：不依赖人工编写完整的调用轨迹，而是让语言模型在大量文本中采样可能的 API 调用，执行后比较加入调用结果能否降低后续语言建模损失，保留真正有用的调用，再用于训练。它说明“何时调用工具、传什么参数、如何利用返回值”可以通过自监督信号学习。不过，真实生产中的工具通常有权限、成本和副作用，不能只靠语言建模损失决定是否调用。

## 3.  Planning：从推理链到任务分解

### 3.1 Chain-of-Thought 与 ReAct

Chain-of-Thought（CoT）提示让模型在给出答案前生成中间推理步骤，在算术、常识和符号推理任务上能显著改善表现。但 CoT 仍然发生在模型内部：它不能自动获取新信息，也不能保证每一步都符合外部事实。

ReAct 把推理与行动交错起来：模型先写出当前思考，再决定一个动作，观察工具返回，然后继续思考。这样，推理被外部观察不断校正，适合需要查资料、核对状态的任务。ReAct 的局限也很实际：如果工具返回噪声、模型误读结果，错误会沿着轨迹传播；模型可能陷入重复调用，或者在没有新信息时继续“编造思考”。工程上必须设置最大步数、超时、重复检测和终止条件。

### 3.2 任务分解与搜索

对长任务，常见做法是先做任务分解：把目标拆成子任务，排出依赖关系，再逐项执行。它可以是显式的计划—执行结构，也可以是隐式的待办列表。分解能降低单步难度，但计划本身可能错误，因此需要根据执行结果重新规划，而不是把第一版计划当成不可更改的真理。

当动作空间大、需要比较多个方案时，可以使用树搜索或蒙特卡洛树搜索（MCTS）之类的结构：每个节点代表部分状态或部分解，展开候选动作，用价值模型或验证器评估，再决定回溯或继续。搜索能提升组合问题的求解质量，但成本高、对评估函数敏感，且在真实世界中“回滚”一个动作往往并不容易。对大多数业务 Agent，清晰的状态机、工具校验和重试策略，比复杂的搜索更可靠。

## 4.  Agent Memory

Agent 的记忆可以分为几层。

**短期/工作记忆**就在当前上下文里：对话历史、当前计划、工具返回、临时草稿。它受上下文窗口限制，需要摘要、裁剪和结构化表示；把重要状态写成待办列表或 JSON，通常比无限追加聊天记录更稳。

**长期记忆**存放在外部：向量库、关系数据库、文件系统或知识图谱。它可以保存用户偏好、过去的任务结果、领域知识和经验规则。长期记忆的关键不只是“能检索”，还包括写入策略：什么值得存、何时去重、保留多久、如何保护隐私、冲突时以哪条为准。只写不清理会让检索越来越嘈杂，只依赖相似度又可能召回过期或错误的记忆。

**外部状态**则是任务本身的事实：订单号、工单状态、代码仓库、文件内容。它不应被当成“模型记住的东西”，而应通过工具读取和修改。Generative Agents 把记忆组织成带时间戳的记忆流，并综合新近性、重要性和相关性检索，还让智能体定期反思生成更高层记忆，用于长时间的模拟行为。这类设计很有启发，但从模拟走向生产时，一致性和权限控制仍是核心难题。

## 5.  错误处理与安全

Agent 的安全边界必须由运行时而不是模型承诺来保证。首先是**工具权限最小化**：只暴露完成任务所需的工具和参数范围，写操作与读操作分离，高风险动作要求人工确认。其次是**沙箱与隔离**：代码执行、浏览器操作和文件读取应在受限环境中进行，限制网络出口和文件系统范围。再次是**输入信任分级**：网页、邮件、检索文档和工具返回值都可能包含提示注入，不能把它们当作系统指令；系统提示、用户指令和工具数据应有明确边界，并对敏感动作做二次校验。

错误处理要区分可重试错误与不可重试错误：网络超时可以退避重试，参数错误应把校验信息反馈给模型，权限拒绝则不应反复尝试。写操作要考虑幂等键、事务和回滚，避免模型重试导致重复下单。审计日志应记录每一步的输入、工具调用、参数和结果，既用于排障，也用于评估安全事件。

## 6.  一个最小 Python Agent 循环

下面的代码展示协议骨架，不依赖任何厂商 SDK，也不包含真实 API 密钥：

```python
import json


def run_agent(question, llm, tools, max_steps=8):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_steps):
        reply = llm.chat(messages, tools=tool_specs(tools))
        if reply.type == "final":
            return reply.content
        if reply.type != "tool_call":
            raise ValueError("unexpected model output")

        name = reply.name
        args = json.loads(reply.arguments)
        if name not in tools:
            observation = {"error": "unknown tool"}
        else:
            try:
                # 生产环境还应做 Schema 校验、超时、权限检查和沙箱隔离
                observation = tools[name](**args)
            except Exception as exc:
                observation = {"error": str(exc)}

        messages.append(reply.raw_message)
        messages.append({
            "role": "tool",
            "name": name,
            "content": json.dumps(observation, ensure_ascii=False),
        })
    return "达到最大步数仍未完成"
```

真正的实现还需要工具描述、流式输出、取消、重试、token 预算和持久化状态；这段代码的价值在于说明“模型只产出调用请求，运行时负责执行和回填”这一核心边界。

## 7.  与 RAG 的关系及评估

RAG 与 Agent 不是互斥概念。基础 RAG 是一条固定的“检索一次 → 生成”流水线；Agent 则把检索当作一种工具，自行决定是否检索、改写几次查询、是否需要比较多个来源，并在检索不到时换策略。反过来，Agent 也需要 RAG 提供私有知识和可追溯证据。若任务只需要一次检索就能回答，固定 RAG 通常更便宜、更可控；只有当任务需要多轮探索、工具协作或根据反馈修正时，Agent 的复杂度才值得付出。

评估 Agent 不能只看最终答案。至少应关注：任务成功率、工具选择与参数正确率、轨迹步数与成本、对工具失败和异常输入的鲁棒性、安全违规率、人工接管率。长任务中错误会复合，单步 95% 的正确率经过十步也可能明显下降；因此需要逐步验证、可恢复状态和真实的端到端测试，而不是只在一个演示用例上观察“看起来很智能”。

## 参考资料

1. Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao. *ReAct: Synergizing Reasoning and Acting in Language Models*. 2022. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
2. Jason Wei, Xuezhi Wang, Dale Schuurmans, et al. *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. 2022. [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)
3. Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, et al. *Toolformer: Language Models Can Teach Themselves to Use Tools*. 2023. [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)
4. Joon Sung Park, Joseph C. O'Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, Michael S. Bernstein. *Generative Agents: Interactive Simulacra of Human Behavior*. 2023. [arXiv:2304.03442](https://arxiv.org/abs/2304.03442)
5. Shunyu Yao, Dian Yu, Jeffrey Zhao, et al. *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*. 2023. [arXiv:2305.10601](https://arxiv.org/abs/2305.10601)
