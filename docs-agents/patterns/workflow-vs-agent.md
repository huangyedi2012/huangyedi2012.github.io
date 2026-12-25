---
draft: true
sidebar_position: 2
title: Workflow 与 Agent：先问需不需要循环
description: 不是所有 LLM 应用都需要 Agent——固定流程的 workflow 模式（链式、路由、并行、编排者-执行者、评估者-优化者）与自主循环的 agent 模式各自的适用面；用任务开放度、可控性、延迟与成本、可验证性四个维度做选型；"先证明简单方案不够，再上 Agent"
keywords: [Workflow, Agent, 工作流, 模式选型, prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer, 自主性, 复杂度, 成本, 决策树]
---

# Workflow 与 Agent：先问需不需要循环

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)。
- **要回答的问题**：一个"读邮件 → 分类 → 起草回复"的需求需要 Agent 吗？五种 workflow 模式分别解决什么？判断标准是什么？
- **与站内其他文章的分工**：循环内部的规划见《规划与任务分解》（规划中）。"能用工作流表达的就不要用 Agent 循环"这个同款结论，以及代码优先、判断交给决策模型的做法，见 [Jev 使用模式](/jev/usage/patterns)。

## 大纲（建议）

1. 区分：workflow 是代码预先编排的 LLM 调用；agent 是 LLM 自己决定步骤
2. 五种 workflow 模式：prompt chaining、routing、parallelization、orchestrator-workers、evaluator-optimizer——各一句话、各一个例子
3. Agent 模式适合什么：开放式任务、步数不可预知、环境反馈丰富
4. 选型四维：任务开放度、可控性要求、延迟与成本预算、结果可验证性
5. 决策树：从最简单的开始，量出不足再加自主性
6. 混合形态：workflow 里嵌一个小 agent；agent 的某一步交给确定性代码或决策模型
7. 速查表

## 参考材料

- Anthropic, Building Effective Agents（2024）
- OpenAI, A Practical Guide to Building Agents（2025）
- 站内：[Jev 使用模式](/jev/usage/patterns)
