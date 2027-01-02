---
title: "RAG：检索增强生成、Retrieval 与 Vector Database"
date: 2027-01-01T14:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "完整梳理 RAG：从文档切分、BM25/稠密检索、HNSW/IVF 向量索引、重排与上下文拼装，到 RAGAS 类评估维度、工程伪代码和知识冲突等局限。"
summary: "完整梳理 RAG：从文档切分、BM25/稠密检索、HNSW/IVF 向量索引、重排与上下文拼装，到 RAGAS 类评估维度、工程伪代码和知识冲突等局限。"
categories: ["Advanced Topics"]
tags: ["RAG", "检索增强生成", "向量数据库", "HNSW", "BM25"]
series: ["高级专题"]
weight: 60
ShowToc: true
math: true
---

> 大模型的知识被压缩在参数里：训练截止后发生的事不知道，私有文档没见过，回答错了也很难给出可核查的出处。检索增强生成（Retrieval-Augmented Generation，RAG）把“查资料”接到生成之前，让模型在回答时参考外部文本。它听起来像“搜索 + 提示词”，但真正决定效果的往往是检索、切分、重排和评估这些细节。

## 1.  动机：为什么需要检索

参数化知识有三个天然限制。第一是**时效性**：重新训练或持续预训练的成本很高，模型无法自动获知最新文档。第二是**私有性**：企业内部规章、代码库、客服记录不适合也不应该全部灌进权重。第三是**可追溯性**：用户需要知道答案来自哪份文件、哪一节，而纯生成模型只能给出看似合理的文本，容易产生幻觉。

RAG 的基本假设是：与其让模型记住所有事实，不如在需要时把相关证据取出来放进上下文，让模型基于证据回答。Lewis 等人在 2020 年提出的 RAG 把稠密检索器与生成器联合训练，并在多个知识密集型任务上展示了检索带来的收益。今天的工程实践通常不再端到端训练检索器与 LLM，而是把检索、重排和生成拆成可独立优化的模块。

## 2.  基本流程

一个完整的 RAG 系统分为离线和在线两部分。

- **离线索引**：采集文档 → 解析正文与表格 → 切分成 chunk → 生成 embedding → 写入向量索引与元数据存储。
- **在线查询**：用户问题 → query 改写/扩展 → 编码为向量或构造关键词 → 检索候选 → 重排 → 拼装上下文 → 交给 LLM 生成答案与引用。

这里每一环都可能成为瓶颈。解析不好会把表格拆碎，切分不好会让证据跨 chunk 断裂，检索不好会直接给出无关材料，重排不好会把真正有用的片段挤出上下文。RAG 不是“把 top-k 塞给模型”那么简单，而是一条需要逐段评估的流水线。

## 3.  Retrieval：稀疏、稠密与混合

### 3.1 稀疏检索：BM25

BM25 基于词项匹配和倒排索引，是经典的稀疏检索方法。对查询 \(q\) 和文档 \(d\)，它大致计算

\[
\operatorname{BM25}(q,d)=
\sum_{t\in q}\operatorname{IDF}(t)\,
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\left(1-b+b\frac{|d|}{\operatorname{avgdl}}\right)},
\]

其中 \(f(t,d)\) 是词项频率，\(|d|\) 是文档长度，\(\operatorname{avgdl}\) 是平均文档长度，\(k_1,b\) 控制词频饱和与长度归一化。BM25 对专有名词、型号、数字、错误码等精确匹配非常有效，不需要 GPU，可解释性强；缺点是难以处理同义改写和跨语言语义匹配。

### 3.2 稠密检索：双编码器

稠密检索训练两个编码器，分别把查询和文档映射为向量：

\[
e(q)=E_q(q)\in\mathbb{R}^{d},\qquad e(d)=E_d(d)\in\mathbb{R}^{d},
\]

再用内积或余弦相似度打分。DPR（Dense Passage Retrieval）用双编码器在问答对上训练，采用 batch 内负样本和 BM25 挖出的难负样本，把检索从“词面匹配”推进到“语义匹配”。稠密检索能召回同义表达和相关段落，但需要大量训练数据和向量索引，对领域外文本、稀有实体和需要精确字符串匹配的查询不一定可靠。

### 3.3 混合检索

实际系统常把 BM25 与向量检索结合：两路各自召回候选，再按加权分数或倒数排名融合（RRF）合并。稀疏检索补足精确匹配和未登录词，稠密检索补足语义泛化；对于企业知识库、电商和客服场景，这种混合方案通常比单一路线更稳。候选合并后还可以用 cross-encoder 或 LLM 做重排：把 query 与每个候选拼在一起送入交互式模型，逐对打分。重排更准，但计算量随候选数线性增长，通常只用于 top-50 到 top-100 的精排阶段。

## 4.  Vector Database 与 ANN 索引

当文档向量达到百万、亿级时，逐一计算内积的暴力检索 \(O(Nd)\) 已不可接受，需要近似最近邻（ANN）索引。向量数据库在 ANN 之上增加元数据过滤、增删改、持久化、分片和混合检索等能力。

**HNSW**（Hierarchical Navigable Small World）构建多层邻近图：上层稀疏，负责快速跳转；下层稠密，负责精细搜索。查询从顶层入口点出发，在每层贪心地向更近的邻居移动，再到下一层继续。参数 \(M\) 控制每个节点的邻居数，\(efConstruction\) 影响建图质量，\(efSearch\) 控制查询时的候选队列大小。HNSW 通常召回率高、查询快，但图结构和向量的内存占用较大，更新和删除也更复杂。

**IVF**（Inverted File）先用 k-means 把向量聚成若干簇，查询时只扫描最近的 \(nprobe\) 个簇。它的内存开销相对小、适合大规模数据，但簇数和 \(nprobe\) 需要调参；当查询落入错误簇时会漏召回。两类索引都在“召回率—延迟—内存”之间做权衡，常与乘积量化（PQ）等向量压缩方法组合。元数据过滤也很重要：如果先做向量检索再过滤租户或权限，可能把合格结果全部过滤掉；更稳妥的是在索引层支持过滤，或扩大候选集后再筛。

## 5.  Chunk 策略、元数据与 Query 改写

chunk 是检索的基本单位。固定长度切分简单，但容易把句子、表格或代码块截断；按段落/标题/语义切分更自然，却要处理层级和长度不一致。常见做法包括：带重叠的滑动窗口、按 token 数切分、父文档—子块索引（小块用于匹配，大块用于提供给 LLM）、为表格和代码保留结构信息。chunk 太大，embedding 被无关内容稀释、检索不精准；太小，上下文缺失、单块无法回答。chunk 长度应与 embedding 模型、查询类型和 top-k 预算一起调。

元数据决定系统能否“取对范围”：来源、章节、时间、版本、租户、权限、语言、文档类型。查询侧则常需要改写：多轮对话中把“它”消解成明确实体，把口语化问题扩展为关键词和同义表达，或把一个复杂问题拆成多个子查询。改写也会引入风险，可能改变用户意图；因此最好保留原问题，对改写结果做回退，并在多跳问题上分别检索再综合。

## 6.  重排、上下文拼装与评估

重排之后要把证据拼进上下文。需要注意去重、按相关度与来源多样性排序、控制 token 预算、保留引用编号，并避免把互相冲突的材料无标记地混在一起。即使检索正确，模型也可能忽略中间位置的证据，这与[长上下文](/posts/advanced-long-context/)中讨论的位置偏差有关；把最关键的证据放在显眼位置、减少无关噪声，往往比重排分数的小幅提升更有效。

评估应拆成检索和生成两层。检索层关注 Recall@k、Precision@k、MRR、nDCG 等；生成层关注答案正确性、忠实度（faithfulness，回答是否由给定上下文支持）、答案相关性（answer relevance）、上下文精确率/召回率，以及引用是否正确。RAGAS 等框架把这些维度组织成可自动计算的指标，其中不少依赖 LLM-as-judge，因此需要用人工标注校准，并注意裁判模型自身的偏见。线上还应监控无答案率、拒答率、延迟、token 成本和用户反馈。

一个最小工程骨架如下：

```python
def answer(question, history, tenant_id, store, llm, embed, rerank):
    q = rewrite_query(question, history)
    candidates = store.search(
        vector=embed(q),
        top_k=50,
        filters={"tenant_id": tenant_id},
    )
    ranked = rerank(q, candidates, top_n=6)
    context, citations = pack_context(ranked, max_tokens=3000)
    prompt = build_prompt(q, context, require_citations=True)
    return llm.generate(prompt, citations=citations)
```

这里的 `rewrite_query`、`rerank`、`pack_context` 都需要针对业务数据实现和评测；伪代码省略了缓存、超时、鉴权和降级逻辑。

## 7.  局限与工程现实

RAG 的第一个局限是**检索错误会直接支配生成**：召回不到正确证据，再强的 LLM 也只能猜测；召回噪声太多，模型又会被误导。第二是**知识冲突**：检索文档与模型参数记忆、或不同文档之间可能矛盾，系统需要明确优先级、时间戳和冲突提示，而不是假装所有上下文都同样可信。第三是**上下文预算**：更多 chunk 并不等于更好，长上下文会带来成本、延迟和中间遗忘。第四是**安全**：检索内容可能包含提示注入，若直接拼进系统提示，外部文档就能影响模型行为；权限过滤也必须在检索层完成，不能只靠提示词。第五是**时效与一致性**：文档更新后索引要及时重建，否则会出现“文件已改、答案仍旧”的问题。

因此，RAG 的很多工作其实发生在模型之外：数据治理、切分策略、混合检索、重排、评估和可观测性。它也不能替代微调——微调塑造行为和格式，RAG 提供可更新的外部事实；两者常常组合使用。当系统需要多轮自主搜索、比较和验证时，RAG 还会进一步演化为具备工具调用与规划能力的 [Agent](/posts/advanced-agents/)。

## 参考资料

1. Patrick Lewis, Ethan Perez, Aleksandra Piktus, et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
2. Vladimir Karpukhin, Barlas Oğuz, Sewon Min, et al. *Dense Passage Retrieval for Open-Domain Question Answering*. 2020. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906)
3. Yury A. Malkov, Dmitry A. Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*. 2020. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
4. Yunfan Gao, Yun Xiong, Xinyu Gao, et al. *Retrieval-Augmented Generation for Large Language Models: A Survey*. 2023. [arXiv:2312.10997](https://arxiv.org/abs/2312.10997)
