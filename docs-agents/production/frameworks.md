---
draft: true
sidebar_position: 5
title: 框架与 SDK：LangGraph、Agents SDK 与自己写循环
description: Agent 框架替你做了什么、抽象掉了什么——LangGraph 的图与检查点、OpenAI Agents SDK 与 Claude Agent SDK 的循环 + 工具 + 交接、PydanticAI 的类型安全、AutoGen / CrewAI 的多 Agent、Dify / Coze 类低代码编排；评估维度（控制力、可观测、持久化、模型可移植），"循环很短、抽象很薄"时自己写反而更清晰，以及一张选型表
keywords: [Agent 框架, LangGraph, OpenAI Agents SDK, Claude Agent SDK, PydanticAI, AutoGen, CrewAI, Google ADK, Dify, Coze, SDK, 低代码, 选型]
---

# 框架与 SDK：LangGraph、Agents SDK 与自己写循环

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同专题的《手写最小 Agent》（规划中）。
- **要回答的问题**：不用框架行不行？各框架的核心抽象是什么、什么时候成为束缚？换模型要改多少代码？
- **与站内其他文章的分工**：手写循环见《手写最小 Agent》、可观测与持久化见《可靠性与可观测》（规划中）。本篇做横向对比。信息时效强，成文时在开头加"信息时效"说明（参考 [Jev 模型](/jev/) 首页的做法）。

## 大纲（建议）

1. 框架的本质：循环 + 工具注册 + 状态与持久化 + 可观测 + 多 Agent 编排
2. LangGraph：节点与边组成的状态机、检查点、人工介入
3. OpenAI Agents SDK 与 Claude Agent SDK：极简循环、工具、交接、内置追踪
4. PydanticAI：类型校验与结构化输出
5. 多 Agent 框架：AutoGen / AG2、CrewAI、Google ADK
6. 低代码平台：Dify、Coze 一类适合谁
7. 协议层：MCP 让工具接入与框架解耦
8. 自己写：什么时候更好
9. 选型表

## 参考材料

- 各框架的官方文档
- Anthropic, Building Effective Agents（2024）中关于框架的建议
- Simon Willison 关于"Agent 就是带工具的循环"的论述（2025）
