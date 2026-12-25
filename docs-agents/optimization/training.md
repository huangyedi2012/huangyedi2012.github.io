---
draft: true
sidebar_position: 3
title: 训练 Agent 模型：工具调用 SFT 与 Agentic RL
description: Agent 能力是怎么训进模型的——工具调用数据的 SFT（合成轨迹、多轮格式、loss mask）、多轮 RL 的难题（稀疏且延迟的奖励、环境与 rollout 成本、上下文超长）、可验证奖励与评分细则（rubric）奖励、并行环境与异步 rollout 基础设施、搜索 / 编程 / 计算机使用领域的 RL 实例，以及"什么时候该自己训"的判断
keywords: [Agentic RL, 智能体 RL, 工具调用训练, Agent SFT, 多轮 RL, 可验证奖励, rubric 奖励, rollout, 环境, AgentTuning, Search-R1, RAGEN, 计算机使用 RL, 强化微调]
---

# 训练 Agent 模型：工具调用 SFT 与 Agentic RL

:::note[🚧 占位页 · 规划中 · P2]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[LLM 训练](/llm-training/)专题的 [SFT：监督微调](/llm-training/fine-tuning/sft) 与 [GRPO 与可验证奖励](/llm-training/fine-tuning/grpo)。
- **要回答的问题**：模型是怎么学会"该调工具时调工具"的？多轮 RL 和单轮 GRPO 差在哪？环境从哪来、rollout 为什么贵？没有标准答案的任务怎么给奖励？
- **与站内其他文章的分工**：通用 RL 算法在训练专题；Jev 类决策模型的训练见 [Jev 训练原理](/jev/training/overview)。本篇只讲 Agent 特有的部分。
- **发布后顺手改**：[Agent 概述](../overview.md) 末尾"Agent 的工具调用能力怎么训出来"的链接目前指向 GRPO 篇，届时改到本篇。

## 大纲（建议）

1. 能力来源：预训练语料里的工具痕迹 → SFT 教格式 → RL 教"何时用、用哪个"
2. SFT：工具调用数据合成（从 API 文档生成调用轨迹）、多轮格式与 loss mask、错误恢复样本
3. 多轮 RL 的难点：奖励稀疏且延迟、轨迹长、信用分配、环境不稳定
4. 奖励设计：可验证奖励（测试通过、答案匹配）、评分细则奖励 + 小模型裁判、过程奖励
5. 上下文瓶颈：长轨迹超窗口 → 把摘要式上下文管理也纳入训练目标
6. 基础设施：并行环境（容器化的 MCP 环境）、异步 rollout 与训练重叠
7. 实例：搜索型、工具使用型、计算机使用型（大规模虚拟桌面 RL）
8. 小模型的强化微调：结构化执行 + RFT
9. 什么时候自己训：提示与工具设计到位后仍有稳定瓶颈
10. 速查表

## 参考材料

- Zeng et al., 2023, AgentTuning: Enabling Generalized Agent Abilities for LLMs；Qin et al., 2023, ToolLLM
- Jin et al., 2025, Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning
- Wang et al., 2025, RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning
- Kimi K2（2025）报告中大规模 agentic RL 的部分；COMPUTERRL（ICLR 2026）
- Beyond the Context Window: Scaling Agentic RL via End-to-end Optimized Context Compression（ACL 2026）；MCP-Universe RL（2026）
