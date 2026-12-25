---
draft: true
sidebar_position: 4
title: 上下文工程：预算、裁剪与压缩
description: 上下文窗口是 Agent 唯一的工作记忆，且越满越贵越笨——窗口的预算分配（系统提示、工具定义、历史、工具结果）、工具输出的裁剪与结构化、历史压缩与触发时机、把状态外置成文件与笔记再按需读回、子 Agent 隔离上下文、位置效应与注意力预算，以及按需（JIT）加载工具与知识
keywords: [上下文工程, context engineering, 上下文窗口, 上下文压缩, compaction, 上下文裁剪, 注意力预算, lost in the middle, 工具输出, 子 Agent, 状态外置, JIT 检索, context rot]
---

# 上下文工程：预算、裁剪与压缩

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)（记忆一节）；「LLM 基础」专题的《提示与上下文学习》（规划中）。
- **要回答的问题**：一条长任务跑几十轮后模型为什么"变笨"？什么时候压缩、压什么、保留什么？工具返回的大 JSON 该怎么进上下文？上下文是不是越多越好？
- **与站内其他文章的分工**：窗口长度是怎么训练出来的见 [位置编码与 RoPE](/llm-basics/rope)；推理侧长上下文的成本与前缀缓存在「LLM 推理」专题（规划中）；跨会话的记忆见《记忆系统》（规划中）。本篇讲会话内的上下文治理。

## 大纲（建议）

1. 把上下文当资源：容量、成本（每个 token 都要预填充）、注意力质量三重约束
2. 预算分配：系统提示与工具定义是固定开销；给历史和工具结果留多少
3. 工具结果治理：截断、分页、字段过滤、先摘要再入上下文；结果落盘、只回路径
4. 历史压缩：滚动摘要、compaction 的触发阈值与保留策略（最近几轮留原文）
5. 状态外置：文件、笔记、todo 列表当外部工作记忆，按需读回
6. 子 Agent 与隔离：把脏上下文关在子任务里，只回传结论
7. 质量因素：位置效应、干扰信息、"上下文越满推理越不稳"的实证
8. 按需加载：用到才检索工具定义与知识，而不是一次全塞
9. 速查表

## 参考材料

- Liu et al., 2023, Lost in the Middle
- Anthropic, Effective Context Engineering for AI Agents（2025）
- Chroma, Context Rot（2025）；Context Engineering: From Prompts to Corporate Multi-Agent Architecture（2026）
- Packer et al., 2023, MemGPT
