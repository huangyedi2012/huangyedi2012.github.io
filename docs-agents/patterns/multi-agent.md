---
draft: true
sidebar_position: 4
title: 多智能体：拓扑、通信与代价
description: 什么时候值得上多个 Agent——编排者-执行者、流水线交接、并行子 Agent、辩论与互审、群聊几种拓扑；上下文隔离与信息传递（只回传结论）、共享状态、错误级联与成本倍增；Anthropic 多 Agent 研究系统的经验（token 用量可达对话的十几倍），以及"先证明单 Agent 不够"的原则
keywords: [多智能体, multi-agent, 编排者, orchestrator, 子 Agent, 辩论, 互审, 群聊, 上下文隔离, 错误级联, Agent 团队, 拓扑, handoff, 交接]
---

# 多智能体：拓扑、通信与代价

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)（多智能体一节）；同专题的《上下文工程》（规划中）。
- **要回答的问题**：多 Agent 比"一个带工具的 Agent"好在哪、贵在哪？子 Agent 之间传什么——全部过程还是只传结论？并行子 Agent 的结果怎么合并？怎么证明"单 Agent 不够"？
- **与站内其他文章的分工**：具体场景里的用法见「应用专题」——编程 Agent 的写与审、Deep Research 的并行检索、Computer Use 的多 Agent 分解（均规划中）。本篇讲通用拓扑与代价。

## 大纲（建议）

1. 为什么多 Agent：上下文隔离、并行、专门化（不同模型与工具）、互相检查
2. 拓扑：编排者-执行者、流水线与交接、并行子 Agent、辩论与评审对、群聊
3. 通信：传结论不传过程；结构化交接（摘要 + 产物引用）；共享文件系统
4. 并行与合并：任务图式分解、结果汇总与冲突消解
5. 代价：token 与成本倍增、错误级联、协调开销、延迟不一定更低
6. 实证：Anthropic 多 Agent 研究系统的经验数字与做法
7. 何时升级：单 Agent 的明确瓶颈——上下文过长、需要并行探索、需要独立评审
8. 速查表

## 参考材料

- Anthropic, How We Built Our Multi-Agent Research System（2025）
- Wu et al., 2023, AutoGen；Hong et al., 2023, MetaGPT
- Cemri et al., 2025, Why Do Multi-Agent LLM Systems Fail?
- Li et al., 2024, More Agents Is All You Need
