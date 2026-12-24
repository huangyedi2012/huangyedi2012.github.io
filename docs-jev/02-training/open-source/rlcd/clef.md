---
slug: /open-source/clef
sidebar_position: 3
title: Clef 与 Clef-flash
description: Cloudflare 的 Clef：冻结 Qwen3.8-27B/3.5-9B + routing head + LoRA r=256，标签平滑 CE + Brier，RLCD 作次级目标；带 vision、64k context，Apache-2.0
keywords: [Clef, Cloudflare, label smoothing, Brier, RLCD, LoRA r256, vision, Workers AI]
---

# Clef 与 Clef-flash

> **开发方 · Cloudflare（Workers AI 团队）**：全球云与网络公司，Workers AI 是其 serverless AI 推理平台；Clef 由该团队发布，已用于内部威胁情报等场景，托管于 Workers AI。

Cloudflare Workers AI 团队的 Jev-API 兼容决策模型，训练方法写得最完整的工业界方案之一。带 **vision encoder**（能分类图像，Jev 仅文本）和 **64k context**（Jev 32k）。HF 上 **Apache-2.0** 完全开源，也可在 Workers AI 上托管。

| 项目 | 内容 |
| --- | --- |
| 基座 | Clef：Qwen3.8-27B（冻结）；Clef-flash：Qwen3.5-9B（冻结） |
| 数据 | 内部合成数据：对字段顺序、提示词、schema 结构做排列组合（规模未公开） |
| 损失 | 标签平滑交叉熵 + Brier；**RLCD 作次级优化目标** |
| 校准 | 未公开细节 |
| 结果 | BANKING77 macro-F1 **94.20**（Jev 79.74）；WorkflowEvals 4 项中 3 项胜 Jev |
| 榜单 | Clef **=19** · Full 54.92 / Public 61.71（flash =29 · Full 44.43） |

## 训练方法

- 冻结基座，**jointly optimized routing head + rank-256 LoRA**；
- 主损失：valid schema 输出上的**标签平滑交叉熵** + **Brier loss**（细化概率校准）；
- 次级目标（自研 RLCD）：对相邻序数选项给 partial credit、奖励完全精确的记录输出、加 reference penalty 防分布漂移；
- 架构 = option-specific evidence routing + joint cross-field attention + schema-bound scoring，配 lexical prior；推理 prefill-only、并行打分 schema 选项。

Cloudflare 另有面向客户的 RL 微调平台：AI Gateway 采集数据 → Workers AI 生成 rollouts → Containers 作 RL sandbox → Trainer 更新权重 → BYO Model 重新部署。

## 评测（博客自报）

| 基准 | Clef | Clef-flash | Jev | Kev 9B |
| --- | --- | --- | --- | --- |
| BFCL case exact | 98.47 | **98.76** | 95.75 | 94.51 |
| BANKING77 macro-F1 | **94.20** | 90.93 | 79.74 | 84.83 |
| CLINC150+OOS macro-F1 | **97.43** | 66.77 | 89.27 | 79.03 |
| When2Call | 72.37 | 65.58 | **80.97** | 49.62 |
| Amazon ESCI macro-F1 | **57.48** | 57.39 | 55.21 | 49.22 |
| WorkflowEvals（4 项均值） | 3/4 项胜 Jev | — | — | — |

延迟（43 基准）：median 209.3 ms（Clef）/ 38.8 ms（flash）/ 524.1 ms（Jev）。

## 部署

权重在 Hugging Face 的 [`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef) 与 [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash)，Apache-2.0；也可以直接在 Workers AI 上托管。Cloudflare 称它与 Jev **完全接口兼容**，换过去只需改端点、密钥和模型名。

## 原文

- [How we trained Clef](https://blog.cloudflare.com/clef-decision-models)
- 权重：HF `Cloudflare/clef`、`Cloudflare/clef-flash`
