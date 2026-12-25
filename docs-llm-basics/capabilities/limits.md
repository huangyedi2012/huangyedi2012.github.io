---
draft: true
sidebar_position: 4
title: 知识、幻觉与校准：模型知道什么、不知道什么
description: 模型的知识存在哪、为什么会一本正经地胡说、置信度能不能信——参数化知识与上下文知识的区分、幻觉的类型与成因、模型对自己知识的感知、口头置信度为什么不靠谱、校准的直觉（高置信不等于高准确），以及检索、拒答、采样自检这些对策各自的边界
keywords: [知识, 参数化知识, 幻觉, hallucination, 校准, calibration, 置信度, 不确定性, uncertainty, 拒答, 口头置信度, SelfCheckGPT, 能力边界, jaggedness]
---

# 知识、幻觉与校准：模型知道什么、不知道什么

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Transformer 架构](../transformer.md)（FFN 存知识）；同分类的《提示与上下文学习》（规划中）。
- **要回答的问题**：模型的世界知识存在参数里还是上下文里？幻觉是随机的，还是会稳定出现？为什么模型会对错误答案给出高置信度？问它"你有多大把握"能得到可信的答案吗？什么时候必须用外部检索兜底？
- **与站内其他文章的分工**：校准的数学定义、ECE 与温度缩放见 [温度缩放与 ECE](/llm-training/loss-functions/calibration)；为程序化决策提供校准概率的另一条路线见 [Jev 模型](/jev/)。本篇站在"用模型的人"的视角讲现象与对策。

## 大纲（建议）

1. 两类知识：参数化知识（来自训练数据、有时效）与上下文知识（提示 / 检索）；两者冲突时听谁的
2. 知识在哪：FFN 作为 key-value 记忆的直觉；为什么"改一条事实"很难
3. 幻觉：分类（不忠实的编造与事实错误）、成因（目标函数只奖励"像"、采样温度、长尾知识）；为什么会稳定地错
4. 能力边界：切分方式带来的算术与计数短板、上下文位置效应、换一种问法就掉的"锯齿边"
5. 模型知道自己不知道吗：P(True) 式的自评；口头置信度为什么不可信
6. 校准的直觉：高置信不等于高准确；校准好的模型在分布外必然犯错（一段）
7. 对策：检索增强、允许说"不知道"、采样自检、把确定性判断交给代码或专用决策模型
8. 速查表

## 参考材料

- Geva et al., 2021, Transformer Feed-Forward Layers Are Key-Value Memories
- Kadavath et al., 2022, Language Models (Mostly) Know What They Know
- Lin et al., 2022, Teaching Models to Express Their Uncertainty in Words
- McCoy et al., 2023, Embers of Autoregression；Ji et al., 2023, Survey of Hallucination in Generative Models
- Kalai & Vempala, 2023, Calibrated Language Models Must Hallucinate
- Manakul et al., 2023, SelfCheckGPT
