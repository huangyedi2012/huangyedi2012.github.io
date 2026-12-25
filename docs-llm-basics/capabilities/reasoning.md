---
draft: true
sidebar_position: 3
title: 思维链与推理模型：测试时计算
description: 让模型"先想再答"为什么更准——思维链、zero-shot CoT 与 self-consistency、搜索式方法，从提示技巧到 RL 训练出的推理模型；测试时计算的并行与串行两种扩展方式、什么时候值得多想，以及思考 token 的成本
keywords: [思维链, chain-of-thought, CoT, self-consistency, Tree of Thoughts, 推理模型, reasoning model, 测试时计算, test-time compute, thinking, 过程奖励, best-of-N, 推理深度, effort]
---

# 思维链与推理模型：测试时计算

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同分类的《提示与上下文学习》（规划中）；[交叉熵与 KL 散度](/llm-training/loss-functions/cross-entropy)。
- **要回答的问题**：同一个模型，写出中间步骤为什么正确率就上去了？提示出来的 CoT 和 RL 训练出来的推理模型差在哪？多采几条再投票、还是让模型想得更长，哪个划算？思考 token 在推理侧要花多少钱？
- **与站内其他文章的分工**：训练侧（RLVR、GRPO、R1 的启示）见 [GRPO 与可验证奖励](/llm-training/fine-tuning/grpo)；采样参数见 [解码策略](/llm-inference/decoding)；思考 token 在 serving 侧的账是「LLM 推理」专题的《推理模型与并行采样》（规划中）。本篇讲"为什么会有效"与"怎么用"。

## 大纲（建议）

1. 现象：直接给答案与写出推导，在数学、代码任务上的差距
2. 思维链为什么有效：把多步计算摊到多段前向，每一步的条件更充分
3. 提示式方法：few-shot CoT、zero-shot CoT、self-consistency（采 N 条投票）、Tree of Thoughts
4. 从提示到训练：过程奖励与结果奖励、RLVR 训出"自己会想"的模型（一段，细节交 GRPO 篇）
5. 测试时计算的扩展：并行（多采）与串行（更长思考）；各自在什么难度区间更优
6. 推理模型的使用：思考预算、effort 档位、什么时候关掉思考
7. 风险：过度思考、思考与答案不一致、能力难迁移到不可验证的领域
8. 速查表

## 参考材料

- Wei et al., 2022, Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
- Kojima et al., 2022, Large Language Models are Zero-Shot Reasoners
- Wang et al., 2022, Self-Consistency Improves Chain of Thought Reasoning in Language Models
- Yao et al., 2023, Tree of Thoughts；Lightman et al., 2023, Let's Verify Step by Step
- Snell et al., 2024, Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters
- Muennighoff et al., 2025, s1: Simple test-time scaling
