---
sidebar_position: 1
title: 基本用法综述
description: Jev 基本用法两步走——先学三种原语（Choice/Score/Noul 的问法与读法），再套使用模式（七个官方架构模式与九种短板应对）
keywords: [Jev, 用法综述, Choice, Score, Noul, 使用模式, 置信度门控]
---

# 基本用法综述

Jev 不生成文本，只对类型化问题返回校准概率。用法固定成两步：**学原语 → 套模式**。

| 步骤 | 文章 | 回答的问题 |
| --- | --- | --- |
| ① 学原语 | [三种原语](./primitives.md) | Choice / Score / Noul（实验性 Box）怎么问、state 怎么写、criteria 怎么组织、置信度阈值设在哪 |
| ② 套模式 | [使用模式](./patterns.md) | 代码优先、原子问题、置信度门控；七个官方架构模式、如何与 LLM 配合、九种已知短板的应对 |

模型怎么选在别处：开源替代（vLLM-SR d3 / Clef / Kev / Lev / Laya / OpenJev 等）的对比、部署命令与选型建议见[开源复现综述里的「模型怎么选」](../02-training/open-source/overview.md)；官方 Jev 的版本与计费以[官方文档](https://docs.typesafe.ai/models)为准。

两条纪律贯穿全组：**代码优先**——把判断写成类型化代码而不是自然语言闲聊；**原子问题**——一次只问一个可判定的点，复杂判断拆成多次调用再组合。理解这两条，三个原语只是语法细节。
