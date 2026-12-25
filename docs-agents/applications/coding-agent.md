---
draft: true
sidebar_position: 3
title: 编程 Agent：harness、工具与反馈循环
description: 为什么代码是 Agent 最先跑通的领域——可执行的反馈循环（编译、测试、运行）；harness 的组成（shell、文件编辑、搜索、lint 与测试）、面向模型的接口（ACI）设计经验、项目级指令文件与技能沉淀、长任务的上下文管理（计划文件、进度笔记）、并行工作区与评审、沙箱，以及 SWE-bench 类评测说明了什么
keywords: [编程 Agent, coding agent, 软件工程 Agent, harness, ACI, Agent-Computer Interface, AGENTS.md, CLAUDE.md, SWE-bench, SWE-agent, OpenHands, 代码审查, worktree, 反馈循环]
---

# 编程 Agent：harness、工具与反馈循环

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)；「核心机制」的《工具调用》《上下文工程》（规划中）。
- **要回答的问题**：编程 Agent 为什么能工作——环境的反馈起了多大作用？接口怎么设计才让模型好用？项目说明文件该怎么写？跑几小时的任务怎么不丢线索？
- **与站内其他文章的分工**：通用工具设计见《工具调用》、通用上下文治理见《上下文工程》（规划中）；评测总论见「工程落地」的《Agent 评测》（规划中）。本篇讲编程场景的特化。

## 大纲（建议）

1. 为什么是代码：环境可执行、结果可验证、失败有明确信号
2. Harness：模型之外的整套装备——循环、工具、权限、上下文策略
3. 工具集：shell、文件编辑（精确编辑与整文件重写）、语义搜索、lint 与测试
4. 面向模型的接口（ACI）：SWE-agent 的经验；文件路径与行号的处理
5. 项目指令文件与技能：AGENTS.md、CLAUDE.md 一类；可复用的技能与命令
6. 长任务：计划文件、进度笔记、todo；测试驱动的小步推进
7. 并行与隔离：git worktree、容器与沙箱
8. 评审：独立评审 Agent；人审的接入点
9. 评测：SWE-bench 系列——"解决了多少真实 issue"
10. 实践清单

## 参考材料

- Yang et al., 2024, SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering
- Jimenez et al., 2024, SWE-bench；OpenHands（2024）；Agentless（2024）
- Anthropic, Claude Code Best Practices（2025）；AGENTS.md（2025）
