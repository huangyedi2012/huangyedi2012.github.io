---
sidebar_position: 0
slug: /
title: 基座模型
description: Gemma 4、Qwen3.8 等开源基座模型的架构解读——混合注意力、线性注意力、softcap，以及决策模型社区为什么选它们
keywords: [Gemma 4, Qwen3.8, Qwen3.5, 基座模型, 混合注意力, Gated DeltaNet, sliding-window, 架构解读]
---

# 基座模型

开源决策模型生态看起来五花八门，但扒开决策头，**骨干只有两大家族**：Google 的 **Gemma 4**（Karpo、Sieve、kudhab、FlexDM、Strands）和阿里淘系的 **Qwen3.x**（GLiDE、AutoJev、OpenJev、Jebadiah、Kev、Nimble、JEV 系列、Lev、Perplexity）。

这个主题拆解它们的架构：混合注意力怎么工作、线性注意力省在哪、logit softcap 是什么、以及"哪些层能改成双向"为什么成了决策模型的公共操作。读懂这些，开源复现综述里的每个训练配方就都能落到具体的层上。

## 文章列表

1. **[Gemma 4 31B 架构](./gemma-4-31b.md)**——60 层混合注意力（10 global + 50 sliding-window）、双向化改造、softcap 与 vLLM 的 v_proj 坑
2. **[Qwen3.8-27B 与 Qwen3.5 系列](./qwen3-8-27b.md)**——48 Gated DeltaNet + 16 full attention 的混合架构、chat/base 起点的实证差异、Apache-2.0 的意义

## 基座 → 决策模型对照

| 基座 | 使用它的开源决策模型 |
| --- | --- |
| Gemma 4 31B | Karpo Decision 31B、Sieve-31B-v4、kudhab、FlexDM-LoRA、munku / Jeffan |
| Gemma 4（全家族 0.8B–31B） | Strands Decider v2 |
| Qwen3.8-27B | GLiDE 27B、AutoJev-27B、OpenJev、Jebadiah-27b、Kev-27B、JEV-27B、Perplexity Decider v1.3 |
| Qwen3.5（0.8B–9B） | Nimble-9B、JEV-9B、Lev（reflex-4b）、Jebadiah 4B/9B、Kev 0.8B/4B/9B、Perplexity flash |
| ModernBERT（150M–421M） | Laya |

想看这些基座被训成了什么，回[开源复现综述](/jev/open-source/overview)。
