---
draft: true
sidebar_position: 2
title: 工具调用：Function Calling 从 schema 到执行
description: 模型怎么"会"调工具、调用请求长什么样、结果怎么回传——工具 schema 的设计原则（描述、参数、一个工具做一件事）、并行调用与串行依赖、工具过多时的检索与按需加载、流式调用、错误信息怎么设计才能让模型自我纠正、工具调用能力从哪训出来，以及"执行永远发生在模型之外"的安全含义
keywords: [Function Calling, 工具调用, tool use, tool call, JSON Schema, 工具描述, 并行工具调用, 工具检索, 错误处理, tool result, 权限检查]
---

# 工具调用：Function Calling 从 schema 到执行

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)；同专题的《手写最小 Agent》（规划中）。
- **要回答的问题**：模型输出的是一个 JSON 而不是一个动作——谁在执行？工具描述写不好会怎样？几十个工具全塞进提示词，模型选得对吗？工具报错时回喂什么信息最能帮模型改正？
- **与站内其他文章的分工**：协议层的标准化见《MCP 协议》（规划中）；JSON 保证合法的解码器机制见「LLM 推理」专题的《约束解码与结构化输出》（规划中）；训练侧见《训练 Agent 模型》（规划中）。本篇讲单个工具的设计与调用流程。

## 大纲（建议）

1. 一次调用的解剖：tools 字段 → 模型输出 tool_call（id、name、arguments）→ 工具结果消息
2. Schema 设计：名字与描述是写给模型看的文档；参数类型、枚举、必填项；含糊的 schema 等于让模型猜
3. 工具粒度：一个工具做一件事；返回值大小控制（分页、截断、摘要）
4. 并行与依赖：一次返回多个调用；有依赖时必须串行
5. 工具太多怎么办：工具检索与按需加载、分组、命名空间
6. 错误设计：可读的报错信息、幂等与重试、超时
7. 流式调用与中途展示
8. 安全含义：模型只提议、代码决定是否执行；权限检查放在执行层
9. 速查表

## 参考材料

- Schick et al., 2023, Toolformer；Patil et al., 2023, Gorilla
- OpenAI Function Calling 文档；Anthropic 的工具使用文档与 Writing effective tools for agents（2025）
- Qin et al., 2023, ToolLLM
