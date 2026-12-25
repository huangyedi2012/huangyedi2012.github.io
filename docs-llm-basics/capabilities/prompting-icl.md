---
draft: true
sidebar_position: 2
title: 提示与上下文学习：Few-shot 为什么有效
description: 不改参数、只在上下文里给几个例子模型就会照做——system / user / assistant 三种角色与 chat 模板的推理侧视角、zero-shot 与 few-shot、示例到底在教什么（格式、任务还是知识）、提示词的顺序与措辞敏感性，以及什么时候用提示、什么时候微调、什么时候检索
keywords: [提示工程, prompt engineering, 上下文学习, in-context learning, ICL, few-shot, zero-shot, chat template, system prompt, 示例选择, 提示敏感, induction heads, 提示 vs 微调]
---

# 提示与上下文学习：Few-shot 为什么有效

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Transformer 架构](../transformer.md)；同专题的《分词与嵌入》（规划中）。
- **要回答的问题**：几个例子为什么能改变模型行为——它是在"学"，还是在调用已有能力？示例的标签写错影响大吗？为什么换个例子顺序结果就变？system prompt、few-shot、检索到的资料在上下文里各占什么位置？
- **与站内其他文章的分工**：上下文学习的发现与涌现叙事见 [GPT-3 篇](/models/openai/gpt3-incontext)；chat 模板的训练侧（loss mask）见 [SFT](/llm-training/fine-tuning/sft)；把提示扩展成 Agent 的上下文管理是「Agent 开发」专题的《上下文工程》（规划中）。本篇讲现象、解释与写法。

## 大纲（建议）

1. 一次请求的解剖：chat 模板把三种角色拼成一条 token 序列（推理侧视角）
2. 从续写到对话：base 与 chat 模型的差别、指令遵循从哪来
3. Zero-shot → Few-shot：示例放几个、怎么选、格式如何统一
4. 示例在教什么：Min et al. 的结论——格式与任务分布比标签正确性更重要；induction heads 的解释
5. 提示的敏感性：示例顺序、措辞、分隔符；评估一次提示改动的正确做法
6. System prompt 的写法：角色、约束、输出格式；长系统提示的成本
7. 提示 vs 微调 vs RAG：一张决策表
8. 常见坑

## 参考材料

- Brown et al., 2020, Language Models are Few-Shot Learners（GPT-3）
- Min et al., 2022, Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?
- Olsson et al., 2022, In-context Learning and Induction Heads
- Lu et al., 2022, Fantastically Ordered Prompts and Where to Find Them
- Sclar et al., 2023, Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design
- Liu et al., 2023, Lost in the Middle: How Language Models Use Long Contexts
