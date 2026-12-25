---
draft: true
sidebar_position: 5
title: 读懂评测：基准、指标与数据污染
description: 模型发布会的数字该怎么看——常见基准在测什么（知识、数学、代码、推理）、指标怎么读（accuracy、pass@k、Elo）、数据污染与过拟合、LLM-as-a-judge 的偏差、从静态跑分到"任务完成率"评测的趋势，以及自己评模型的正确姿势
keywords: [评测, 基准, benchmark, MMLU, GSM8K, HumanEval, GPQA, SWE-bench, pass@k, Elo, LMArena, Chatbot Arena, 数据污染, contamination, LLM-as-a-judge, 过拟合, 评测方法]
---

# 读懂评测：基准、指标与数据污染

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Scaling Law](../scaling-law.md)——"涌现"与度量方式的关系。
- **要回答的问题**：MMLU 90 分意味着什么？pass@1 和 pass@100 差在哪？排行榜的 Elo 是怎么来的、能不能刷？基准分数年年涨，体感为什么未必跟得上？
- **与站内其他文章的分工**：Agent 任务的轨迹评测是「Agent 开发」专题的《Agent 评测》（规划中）；校准类指标（ECE、Brier）见[损失函数专题](/llm-training/loss-functions/overview)；训练过程中的损失评估见 [预训练](/llm-training/pretraining)。本篇讲模型能力评测。

## 大纲（建议）

1. 评测的三层：损失（困惑度）→ 基准分数 → 人类与真实任务
2. 知识与语言：MMLU、HellaSwag、多语言基准
3. 数学与推理：GSM8K、MATH、AIME、GPQA；为什么很快饱和
4. 代码：HumanEval / MBPP 与 pass@k；SWE-bench 的"解决真实 issue"
5. 指标怎么读：few-shot 与 CoT 设定、置信区间；口径不同的报告为什么不可比
6. 偏好与对战：Chatbot Arena 的 Elo；风格与长度偏差
7. LLM-as-a-judge：什么时候可用；位置偏差与自我偏好
8. 数据污染：训练集混入测试题；怎么识别、怎么去污染
9. 从跑分到完成率：OSWorld、Terminal-Bench、GDPval 一类的任务型评测
10. 自己评：选基准、控变量、控提示、留回归集

## 参考材料

- Liang et al., 2022, Holistic Evaluation of Language Models（HELM）
- Hendrycks et al., 2020, MMLU；Cobbe et al., 2021, GSM8K；Chen et al., 2021, HumanEval
- Rein et al., 2023, GPQA；Jimenez et al., 2024, SWE-bench
- Zheng et al., 2023, Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena
- 站内：[基座模型总览](/models/)里"评测从 MMLU 转向完成率"的趋势一段
