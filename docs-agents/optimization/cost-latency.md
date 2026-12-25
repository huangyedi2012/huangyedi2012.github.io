---
draft: true
sidebar_position: 2
title: 成本与延迟优化：模型路由、缓存与小模型
description: Agent 的 token 账比聊天大一个量级——按步骤拆解成本（系统提示、工具定义、历史、输出）；稳定前缀以提高 prompt cache 命中、按步骤难度路由模型、输出裁剪、并行化降延迟、小模型加强化微调在窄任务上逼近大模型 Agent 的路线，以及成本 / 延迟 / 质量的三角权衡
keywords: [成本优化, 延迟优化, 模型路由, model routing, prompt cache, 缓存命中, 小模型, SLM, token 成本, Agent 成本, 级联, 强化微调, RouteLLM, FrugalGPT]
---

# 成本与延迟优化：模型路由、缓存与小模型

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：「核心机制」的《上下文工程》（规划中）；「LLM 推理」专题的《推理性能与成本账》《KV 复用》（规划中）。
- **要回答的问题**：一个 Agent 任务的 token 花在哪几块？提示缓存怎么用才省？哪些步骤可以换小模型而不掉质量？小模型 Agent 真的能逼近旗舰吗？
- **与站内其他文章的分工**：引擎侧的缓存与路由机制在「LLM 推理」专题；训练小模型见《训练 Agent 模型》（规划中）。本篇讲应用层的优化策略。

## 大纲（建议）

1. 拆账：一次任务的 token 分布——固定前缀、工具定义、累积历史、工具结果、输出
2. 稳定前缀：系统提示与工具定义放前面且不变；时间戳与随机 ID 放后面；缓存命中率与折扣
3. 上下文瘦身：工具按需加载、历史压缩（衔接上下文工程篇）
4. 模型路由：按步骤难度选模型；路由器（规则 / 小分类器 / 决策模型）；级联策略
5. 输出侧：思考预算、工具结果回传的限制
6. 延迟：并行工具调用、流式、预取
7. 小模型路线：小模型 + 强化微调 + 结构化执行，在窄任务上逼近大模型
8. 权衡三角与优化清单

## 参考材料

- Ong et al., 2024, RouteLLM: Learning to Route LLMs with Preference Data
- Chen et al., 2023, FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance
- Anthropic, How We Built Our Multi-Agent Research System（2025）中的成本经验
- Scaling Agentic Capabilities, Not Context: Efficient Reinforcement Finetuning for Large Toolspaces（ATLAS，2026）
- 各厂商 prompt caching 的官方文档
