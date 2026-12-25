---
draft: true
sidebar_position: 5
title: Deep Research：多轮搜索、并行子 Agent 与引用
description: 把"查资料写报告"做成 Agent——搜索、阅读、笔记、综合的循环；查询规划与并行子 Agent 检索、来源质量判断与交叉验证、引用与可追溯、中间笔记外置以控制上下文、报告的结构化生成，成本与延迟的现实约束，以及什么时候用轻量的 RAG 就够
keywords: [Deep Research, 深度研究, 搜索 Agent, search agent, 多路检索, 并行子 Agent, 引用, 事实核查, 报告生成, 研究 Agent, BrowseComp]
---

# Deep Research：多轮搜索、并行子 Agent 与引用

:::note[🚧 占位页 · 规划中 · P2]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：「设计模式」的《规划与任务分解》《多智能体》；「应用专题」的《RAG 与检索》（规划中）。
- **要回答的问题**：一次深度研究要多少次搜索、花多少 token？怎么避免读到低质来源？并行子 Agent 怎么分工不重复？引用怎么保证对得上原文？
- **与站内其他文章的分工**：检索组件见《RAG 与检索》；多 Agent 的通用代价见《多智能体》；训练搜索型 Agent 见《训练 Agent 模型》（均规划中）。本篇讲这一种产品形态的完整流程。

## 大纲（建议）

1. 任务形态：开放问题 → 多轮搜索阅读 → 带引用的报告
2. 主循环：澄清问题 → 拆子问题 → 搜索 → 阅读 → 记笔记 → 判断够不够 → 综合
3. 并行：按子问题派发子 Agent；去重与合并
4. 来源治理：质量判断、交叉验证、时效性
5. 上下文控制：中间发现写笔记，不把全文堆进主上下文
6. 引用：生成时绑定来源 ID；事后核查
7. 成本与延迟：一次研究的 token 量级；什么时候用轻量的 RAG 就够
8. 评测：BrowseComp 一类需要多跳查找的基准
9. 速查表

## 参考材料

- OpenAI Deep Research（2025）；Google Gemini Deep Research（2024）
- Zheng et al., 2025, DeepResearcher: Scaling Deep Research via Reinforcement Learning in Real-world Environments
- Anthropic, How We Built Our Multi-Agent Research System（2025）
- OpenAI, BrowseComp（2025）
