---
draft: true
sidebar_position: 2
title: RAG 与检索：分块、混合检索、重排与 Agentic RAG
description: 让模型引用外部知识而不是凭记忆回答——分块策略与 embedding 模型、向量检索与关键词检索的混合、重排模型、查询改写与多路召回、把检索做成工具让 Agent 自己决定查什么查几次（Agentic RAG）、GraphRAG 与结构化知识、RAG vs 长上下文 vs 微调的选型，以及怎么评估检索质量
keywords: [RAG, 检索增强生成, embedding, 向量检索, 混合检索, BM25, 重排, rerank, 分块, chunking, Agentic RAG, GraphRAG, 查询改写, 知识库, RAGAS, Text-to-SQL]
---

# RAG 与检索：分块、混合检索、重排与 Agentic RAG

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)；「核心机制」的《工具调用》（规划中）。
- **要回答的问题**：同样的语料，检索质量为什么差这么多？chunk 开多大？只取向量够不够？模型能一次查对，还是要多轮？知识更新了怎么办？
- **与站内其他文章的分工**：模型自身的知识与幻觉见「LLM 基础」专题的《知识、幻觉与校准》（规划中）；Agent 自己经历的记忆见《记忆系统》（规划中）；多轮搜索的 Agent 形态见《Deep Research》（规划中）。本篇讲面向外部知识库的检索管线。

## 大纲（建议）

1. 朴素 RAG：query → embedding → top-k → 拼进提示；三种失败（检索不到、排不对、用了却答错）
2. 分块：固定长度与语义 / 结构分块、重叠、元数据
3. Embedding 模型与向量库：相似度、维度、多语言；HNSW 一类索引一句话带过
4. 混合检索：BM25 加向量，RRF 融合；精确匹配为什么仍然重要
5. 重排：cross-encoder；召回多、精排少
6. 查询侧：改写、扩展、HyDE、多路召回
7. Agentic RAG：检索作为工具，模型决定查几次、换什么词；自检与纠正
8. 结构化知识：GraphRAG、知识图谱、Text-to-SQL
9. 选型：RAG vs 长上下文 vs 微调——时效、成本、可追溯
10. 评估：检索指标（召回、MRR）与端到端指标（忠实度、相关性）

## 参考材料

- Lewis et al., 2020, Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- Gao et al., 2023, Retrieval-Augmented Generation for Large Language Models: A Survey
- Edge et al., 2024, From Local to Global: A Graph RAG Approach to Query-Focused Summarization
- Asai et al., 2023, Self-RAG；Yan et al., 2024, Corrective Retrieval Augmented Generation
- Ovadia et al., 2023, Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs；RAGAS
