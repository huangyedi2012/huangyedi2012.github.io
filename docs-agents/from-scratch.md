---
draft: true
sidebar_position: 1.5
title: 手写最小 Agent：100 行代码的 ReAct 循环
description: 不用任何框架，用一个模型 API、两个工具和一段 while 循环把 Agent 跑起来——工具的 JSON schema 声明、把工具结果接回消息列表、循环的出口条件、工具报错时的自我纠正；由此看清框架替你做了什么、哪些抽象其实很薄
keywords: [ReAct, 最小 Agent, agent loop, 工具调用, while 循环, JSON schema, 消息列表, 工具结果, 最大步数, 不用框架, 动手实践]
---

# 手写最小 Agent：100 行代码的 ReAct 循环

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](./overview.md)。
- **要回答的问题**：一个 Agent 最少需要哪些零件？工具调用 API 返回的到底是什么？循环怎么停、报错怎么喂回去？框架的几百个概念里哪些是本质？
- **与站内其他文章的分工**：概念见 [Agent 概述](./overview.md)；工具 schema 与协议的细节、框架对比都在后面各分类（规划中）。本篇是动手篇，以可运行的 Python 示例为主，不追求覆盖度。

## 大纲（建议）

1. 零件清单：模型客户端、工具注册表、消息列表、循环
2. 声明工具：名字、描述、JSON Schema 参数
3. 第一次调用：模型返回的是 tool_call（名字 + JSON 参数），不是文本
4. 执行与回喂：结果作为工具角色消息追加，再次调用模型
5. 出口：模型给出最终回答、达到最大步数、连续失败降级
6. 错误恢复：把异常信息原样回喂，看模型自我纠正
7. 上下文管理雏形：截断过长的工具输出
8. 选读：流式输出与并行工具调用
9. 回头看：框架替你做了什么、没做什么

## 参考材料

- Yao et al., 2022, ReAct: Synergizing Reasoning and Acting in Language Models
- OpenAI、Anthropic 的工具使用快速入门文档
- Anthropic, Building Effective Agents（2024）
