---
draft: true
sidebar_position: 3
title: 规划与任务分解：计划、执行、反思
description: 让 Agent 做长链条任务的三类方法——先想后做（显式计划、Plan-and-Execute、ReWOO）、边做边想（ReAct、子目标分解）、做后复盘（Self-Refine、Reflexion 的语言反馈）；动态重规划、分解的粒度、用 todo 列表与任务图承载计划，以及规划失败的模式
keywords: [规划, planning, 任务分解, task decomposition, Plan-and-Execute, ReWOO, ReAct, Reflexion, Self-Refine, 重规划, todo, 子目标, 计划与执行]
---

# 规划与任务分解：计划、执行、反思

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)（ReAct 循环）。
- **要回答的问题**：什么任务值得"先出计划再执行"？计划赶不上变化时怎么重规划？反思什么时候有用、什么时候只是浪费 token？分解到多细合适？
- **与站内其他文章的分工**：推理能力的来源（思维链、测试时计算）见「LLM 基础」专题的《思维链与推理模型》（规划中）；多 Agent 的分工见《多智能体》（规划中）。本篇讲单个 Agent 的规划方法。

## 大纲（建议）

1. 两类循环：边做边想（ReAct：想一步做一步）与先想后做（先出完整计划）
2. 显式计划：Plan-and-Execute、ReWOO（计划与工具调用解耦，省 token）；计划的外部表示
3. 分解粒度：子任务可验证、可委托；过粗与过细的症状
4. 动态重规划：观察与计划冲突时触发；滚动窗口式的计划
5. 反思与自我修正：Self-Refine、Reflexion（把失败经验写成文字反馈带进下一轮）；评估者-优化者循环
6. 搜索式：树搜索与多路径尝试的代价
7. 长任务承载：todo 列表、进度文件、里程碑检查点
8. 失败模式：计划幻觉、一步错步步错、过度反思
9. 速查表

## 参考材料

- Yao et al., 2022, ReAct
- Wang et al., 2023, Plan-and-Solve Prompting；Xu et al., 2023, ReWOO
- Madaan et al., 2023, Self-Refine；Shinn et al., 2023, Reflexion
- Liu et al., 2023, LLM + P: Empowering Large Language Models with Optimal Planning Proficiency
