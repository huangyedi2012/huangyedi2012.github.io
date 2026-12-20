---
sidebar_position: 2
title: Qwen3.8-27B 与 Qwen3.5 系列
description: 阿里的开源基座：64 层混合架构（48 Gated DeltaNet 线性注意力 + 16 full attention）、chat/base 起点的实证差异、Apache-2.0 为什么重要
keywords: [Qwen3.8, Qwen3.5, Gated DeltaNet, 线性注意力, 混合架构, chat base 差异, Apache-2.0, 决策模型基座]
---

# Qwen3.8-27B 与 Qwen3.5 系列

Qwen 系是决策模型开源生态里**铺得最广**的基座——从 0.8B 的入门款到 27B 的旗舰，榜上一半的条目都建在它上面，而且许可证是干净的 **Apache-2.0**。

| 项目 | Qwen3.8-27B | Qwen3.5 系列 |
| --- | --- | --- |
| 开发者 | 阿里巴巴通义 | 阿里巴巴通义 |
| 尺寸 | 27B | 0.8B / 2B / 4B / 8B / 9B（base 与 instruct/chat 双版本） |
| 层数 | **64 层 = 48 Gated DeltaNet + 16 full attention** | — |
| 许可 | Apache-2.0 | Apache-2.0 |

## 混合架构：48 DeltaNet + 16 full attention

Qwen3.8-27B 的 64 层里只有 16 层是标准 full attention，其余 48 层是 **Gated DeltaNet**——线性注意力家族的成员：

- full attention 的 KV cache 随序列长度线性增长，精确但贵；
- DeltaNet 把 KV cache 压缩成一个**固定大小的门控状态**，长序列下显存与速度优势巨大；
- 代价是精确"检索"类任务弱于 full attention——所以 Qwen3.8 保留了 16 层 full attention 混着用。

对决策模型这个取舍几乎免费：判断类任务（分类、是非、量表打分）不需要跨 10 万 token 的精确定位，却受益于 DeltaNet 的速度。这也是它被蒸馏、全参微调、LoRA 反复"翻新"的原因。

## 实证经验：决策模型社区怎么用 Qwen

**起点选 chat 版，不要 base 版。** 这是证据最硬的一条：

- Lev：chat prompt 风格比 plain **高 5.7 分**；base 版微调后 Noul 直接崩到正类基率（0.292），Choice 却有 0.958——ADR-007 的结论是"基座必须用 instruct 版"；
- Jebadiah：chat checkpoint 起点给 4B +2.15 headline、9B +0.64；
- Kev 的 27B 干脆用 Qwen 官方 **post-trained** 版做全参微调的起点。

**全参与 LoRA 的分界。** 27B 全参微调的学习率要压到很小（Kev：backbone 2e-6、head 1e-4）；小型号 LoRA rank 16 就够（Kev、Nimble、Jebadiah 全是 r16）。AutoTrust 的 JEV-9B 更极端：骨干完全冻结，只训 0.5% 参数，System 2 能力零退化（HumanEval 与基座逐字节一致）。

**蒸馏友好。** Perplexity Decider flash（4B）明确从 27B 蒸馏；GLiDE 的多教师蒸馏、JEV-9B 的 KL 蒸馏也都建在 Qwen 系上。

## 谁在用它

| 决策模型 | 用法 |
| --- | --- |
| [GLiDE 27B](/jev/open-source/glide) | 双向化 16 层 full attention + 255-way readout，蒸馏 |
| [Perplexity Decider](/jev/open-source/perplexity-decider) | v1.3（27B 全参）+ flash（4B 蒸馏），gated |
| [AutoJev-27B](/jev/open-source/autojev) | 全参 SFT（agent 自主完成） |
| [OpenJev](/jev/open-source/openjev) | LoRA（会读截图的版本） |
| [Jebadiah](/jev/open-source/jebadiah) | chat 起点 + LoRA r16 + ordinal kernel |
| [Kev 27B](/jev/open-source/kev) | 全参微调 + 0.85/0.15 权重平均 |
| [Nimble](/jev/open-source/nimble) / [JEV-9B](/jev/open-source/autotrust-decider-mini-9b) / [Lev](/jev/open-source/lev) | 9B / 4B 小型号 LoRA |

:::tip[一个趣闻]
Archer Hume 给 Jev 做分词器指纹时，在 192 个公开分词器里发现**最接近的是 Qwen**（415 条探测中 348 条一致）——虽然仍对不上，但这条线索一度是社区猜测 Jev 基座出身的起点。
:::

## 原文

- Qwen 官方模型卡与 GLiDE 论文（[arXiv:2611.26509](https://arxiv.org/html/2611.26509v1)）中的架构描述
- 混合架构的下游实证：Kev 27B 模型卡、Lev TRAINING.md、Jebadiah README
