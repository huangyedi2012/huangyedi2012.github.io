---
sidebar_position: 2
title: Gemma 2 与 Gemini 1.5：蒸馏、交错注意力与百万上下文（2024）
description: Google 两份 2024 技术报告拆解——PaLM 前史与 Gemini 原生多模态、Gemini 1.5 的稀疏 MoE 与 1M 上下文先河、Gemma 2 的局部/全局交错注意力与 logit softcap（Gemma 4 的直系来源）
keywords: [Gemma 2, Gemini 1.5, Gemini 1.0, PaLM, 知识蒸馏, 交错注意力, local attention, global attention, softcap, 百万上下文, 稀疏 MoE, 技术报告]
---

# Gemma 2 与 Gemini 1.5：蒸馏、交错注意力与百万上下文（2024）

:::note[为什么读 Google 系]
Gemma 2 的**局部/全局交错**和 **logit softcap** 在 2026 年的 [Gemma 4](/models/gemma-4-31b) 上原样存活；Gemini 1.5 开启的 1M 上下文竞赛则是[演进路径](/models/google)里 Google 线的转折点。这份报告是理解 Gemma 系所有设计选择的出处。
:::

Google 的架构演进有一条清晰的内部脉络：PaLM 打底（2022）→ Gemini 转原生多模态（2023）→ Gemini 1.5 攻长上下文与 MoE、Gemma 2 把同样的配方做小（2024）。这一篇把前三步讲清，第四步（Gemma 4/Qwen 时代）在[当代两篇](/models/gemma-4-31b)。

## 前史：PaLM 与 Gemini 1.0

**PaLM（2022-04，540B）**在 LLaMA 配方定型之前就试出了几个关键零件：SwiGLU、RoPE、无 bias，以及一个后来没被广泛跟进的**平行层**——attention 与 FFN 并行计算而非串联，换取吞吐。可以说 LLaMA 四件套里有两件是 PaLM 先验的货。

**Gemini 1.0（2023-12）**的技术报告把重心从架构转向**原生多模态**：Ultra / Pro / Nano 三档，从预训练起就联合文本、图像、音频、视频。报告对架构着墨很少（MoE 未确认），但"多模态是训练目标而不是外挂附件"的立场自此定型。

## Gemini 1.5：百万上下文先河（2024-02）

| 项目 | 内容 |
| --- | --- |
| 架构 | **稀疏 MoE** decoder-only（Mixtral 同路线，具体专家数未公开） |
| 上下文 | 标准 128K，部署 **1M**，实验环境验证到 **10M** |
| 长文检索 | 大海捞针类任务在 1M 全长保持 **>99%** 召回 |
| 多模态 | 文本/图像/音频/视频统一进同一上下文 |

两点历史地位：

1. **1M 上下文的行业先河**——比全行业早一年多，直接引发后来的[百万上下文竞赛](/models/)（2026 年 GPT-5.5、Opus 4.6、DeepSeek-V4 相继跟进）；
2. **长上下文的实证方法论**：报告用受控检索任务而非笼统跑分来验证长度利用质量，这套测法后来成了标配。

## Gemma 2：把前沿配方装进小模型（2024-06）

| 项目 | 内容 |
| --- | --- |
| 尺寸 | 2.6B / 9B / 27B（稠密） |
| 注意力 | **局部/全局交错**：局部层滑窗 4096，全局层全量看，每隔一层交替 |
| 输出端 | **logit softcap**：注意力 logits 压到 ±50、最终 logits 压到 ±30（`30·tanh`） |
| 训练 | **知识蒸馏**：从更大的教师模型蒸馏，小模型质量逼近直接预训练 |
| 数据 | 2.6B 约 6T、9B 约 8T、27B 约 13T tokens |

三个设计到 2026 年仍是 Gemma 系的签名：

1. **交错注意力**：滑窗层管局部、少数全局层管远距——Gemma 4 的"50 层滑窗 + 10 层全局"就是把这个比例进一步推向滑窗侧（直觉来自 [Mistral](/models/mistral) 的感受野叠加论证）；
2. **softcap**：用 `tanh` 把 logits 软性压幅，训练更稳、对量化更友好——Gemma 4 保留的最终 `30·tanh` 正是这里的 ±30；
3. **蒸馏式预训练**：小模型不必从零学，直接向大教师对齐——这是"小模型性价比"路线的关键一环。

## 与同代对手的对照（2024）

| | Llama 3 | Mixtral | DeepSeek-V2 | Gemini 1.5 |
| --- | --- | --- | --- | --- |
| 注意力 | GQA | GQA + SWA | **MLA** | 未公开 |
| FFN | 稠密 | **8 专家 top-2** | 细粒度专家 top-6 | 稀疏 MoE |
| 长上下文 | 8K→128K | 32K | 128K | **1M** |
| 省钱的抓手 | 数据规模 | 激活稀疏 | KV 压缩 | 稀疏 + 长上下文产品化 |

四条路线在 2026 年都能找到直系后代——这正是按时间读架构报告的价值。

## 原文

- Chowdhery et al., [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)（2022-04）
- Gemini Team, [Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/abs/2312.11805)（2023-12）
- Gemini Team, [Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context](https://arxiv.org/abs/2403.05530)（2024-02）
- Gemma Team, [Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118)（2024-06）
