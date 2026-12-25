---
draft: true
sidebar_position: 3
title: Agent 评测：轨迹、基准与 LLM 裁判
description: Agent 比"答案对不对"难评得多——分层评测（结果成功、轨迹质量、效率与成本、安全）、任务集从哪来（合成任务、真实日志回放、公开基准）、多次运行的稳定性与 pass^k、用 LLM 当裁判评轨迹的用法与偏差、离线回归集与在线监控、按失败模式归因，以及评测驱动迭代的流程
keywords: [Agent 评测, agent evaluation, 轨迹评测, trajectory, pass^k, tau-bench, τ-bench, WebArena, GAIA, SWE-bench, LLM-as-a-judge, 回归测试, 失败模式, 任务集]
---

# Agent 评测：轨迹、基准与 LLM 裁判

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)（评测一节的展开）；「LLM 基础」专题的《读懂评测》（规划中）。
- **要回答的问题**：没有标准答案的任务怎么判成功？同一任务跑 10 次成功 6 次，这个数字说明什么？用 LLM 当裁判可靠吗？评测集怎么不泄漏进提示词？
- **与站内其他文章的分工**：模型能力的静态基准见「LLM 基础」专题的《读懂评测》（规划中）；各应用场景的专用基准（SWE-bench、OSWorld）在对应篇提到。本篇讲 Agent 特有的轨迹与稳定性评测。

## 大纲（建议）

1. 评什么：结果（任务成功率）、轨迹（步骤是否合理）、效率（步数、token、时延）、安全（有没有越权动作）
2. 任务集：合成任务、线上日志回放、公开基准（τ-bench、WebArena、SWE-bench、GAIA、OSWorld）
3. 环境：可复现的沙箱；工具用 mock 还是真实系统
4. 稳定性：同一任务多次运行的方差；pass^k（k 次全过的比例）
5. LLM 裁判：评轨迹的评分细则、与人工标注的一致性校准、位置偏差与自我偏好
6. 失败归因：按模式分类统计；恢复能力单独评
7. 流程：离线回归集——每次改提示、工具、模型都跑；线上抽样评
8. 反过拟合：防止对着评测集调提示
9. 速查表

## 参考材料

- Yao et al., 2024, τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains
- Zhou et al., 2023, WebArena；Liu et al., 2023, AgentBench；Mialon et al., 2023, GAIA
- Zheng et al., 2023, Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena
- OpenAI、Anthropic 关于 agent 评测的工程文章（2025）
