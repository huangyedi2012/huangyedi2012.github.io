---
slug: /model-lineage
sidebar_position: 1
title: 总览与跨厂商大事记
description: 主流大模型更新路径总览：新一代、点版本、变体、产品层更新四种"更新"怎么区分，2023–2026 跨厂商代际里程碑，以及推理、长上下文、多模态、Agent、价格五条横向趋势
keywords: [大模型版本演进, GPT, Claude, Gemini, DeepSeek, Qwen, Llama, Grok, 发布时间线, 版本类型学]
---

# 总览与跨厂商大事记

:::note[信息时效]
大模型迭代极快，本文信息截至 **2026 年 12 月**。各版本的准确时间、价格与能力描述以各厂商官方公告为准，每篇厂商文章末尾附了官方来源。
:::

这套文章按厂商梳理主流大模型产品线的更新路径：**每一代真正新增了什么**、这条线一直在解决什么问题。本文是入口——先讲清楚"更新"这个词的四种含义，再给一张跨厂商大事记，最后横向看几条所有厂商共同走过的趋势。

## 怎么读"更新"：四种类型

厂商的发布节奏里混着四种完全不同量级的"更新"，混在一起读容易把 SKU 扩张误读成能力跃迁：

1. **新一代（代际）**：推倒重训，能力跨档。如 GPT-4 → GPT-5、Gemini 2.5 → 3、Claude 4 → 5。间隔通常半年以上。
2. **点版本**：同代内的能力升级，训练配方迭代但架构血缘不变。如 GPT-5.1 → 5.2、Claude Opus 4.5 → 4.6、Gemini 3 → 3.1。2026 年起点版本周期缩短到 4–8 周，**点版本的累计变化常常超过一次代际更替**。
3. **变体（SKU 分档）**：同一个模型家族按速度/价格切分——OpenAI 的 Pro / Instant / mini / nano，Anthropic 的 Opus / Sonnet / Haiku，Google 的 Pro / Flash / Flash-Lite，OpenAI 2026 年中的 Sol / Terra / Luna。**变体不是新能力，是同一个能力梯队的价格表。**
4. **产品层更新**：不改脑子、改手脚——工具调用、computer use、记忆、prompt 缓存、上下文压缩、多 agent 编排。这类更新对体感的影响常常超过跑分提升，却是大表里最容易被漏掉的一行。

判断一个发布值不值得关注，先问：它是哪一类？点版本 + 产品层更新的组合（比如 Opus 4.6 的 1M 上下文 + agent teams）往往比一次纯代际更替更能改变使用方式。

## 跨厂商大事记（2023–2026）

只放代际级里程碑，细节见各厂商文章。

| 时间 | 事件 |
| --- | --- |
| 2023-03 | GPT-4 发布；Anthropic Claude、Google Bard 相继上线 |
| 2023-07 | **Llama 2 开源**，可商用开源模型生态起步 |
| 2023-12 | Gemini 1.0（Google）、Qwen 开源（阿里） |
| 2024-02 | Gemini 1.5：**1M 上下文**先河 |
| 2024-06 | Claude 3.5 Sonnet：性价比标杆；10 月配 computer use |
| 2024-09 | **OpenAI o1**：推理模型范式开启（"先思考再回答"） |
| 2024-12 | DeepSeek-V3（671B MoE 开源）；Gemini 2.0 Flash |
| 2025-01 | **DeepSeek-R1**：纯 RL 训练的推理模型开源，引发 API 价格战 |
| 2025-04 | GPT-4.1（1M 上下文）、**Llama 4**（MoE 原生多模态）、Qwen3 |
| 2025-05 | Claude 4（Opus/Sonnet） |
| 2025-08 | **GPT-5**（路由式统一 Instant/Thinking）；Qwen3-Next（线性注意力混合架构） |
| 2025-11 | **Gemini 3 Pro**（首个登顶 LMArena 的 Google 模型）、GPT-5.1、Claude Opus 4.5——三大闭源同年末换代完毕 |
| 2025-12 | GPT-5.2；**DeepSeek-V3.2**（DSA 稀疏注意力 + 思考融入工具调用） |
| 2026-02 | Claude Opus 4.6（1M 上下文 + agent teams）、Gemini 3.1 Pro、**Qwen3.5**（原生多模态 + 线性注意力 MoE） |
| 2026-03 | GPT-5.4 / mini / nano；GPT-5.3-Codex |
| 2026-04 | **DeepSeek-V4 Preview**（1M 上下文、1.6T MoE）；GPT-5.5；Meta **Muse Spark**（Llama 线终结） |
| 2026-07 | GPT-5.6 Sol/Terra/Luna 三档制；Claude Opus 5 |
| 2026-08 | DeepSeek-V4-Pro GA（峰谷定价）；**Qwen3.8-Max**（2.4T 开源） |
| 2026-09 | **GPT-6 Astra**（computer use 前沿）、**Claude Opus 5.5**（思考常开、降价 40%）、Gemini 3.8 Flash、Grok 4.7 |
| 2026-10 | Gemini 4 Argon（元素命名开篇）；Meta **Muse Spark Open**（816B 开放权重） |
| 2026-11 | Gemini 4 Carbon / Hydrogen / Neon（一个月三发）；GPT-6 Sol/Luna 降价与 6.1 Sol |

## 五条横向趋势

**1. 推理从"新模式"变成"默认态"。** 2024-09 的 o1 把"先思考再回答"做成可选模式；到 2026 年，所有旗舰的思考都是常开的，而且不再是开关——Anthropic 的 adaptive thinking、OpenAI 的 adaptive reasoning / effort 分档（low → max）、Google 的 thinking_level，竞争点变成**让模型自己决定想多久**。

**2. 上下文的战争从长度转向经济学。** 2024 年拼"谁有 1M"（Gemini 1.5），2025 年三家旗舰全到 1M（Gemini 3、Opus 4.6、GPT-5.5、DeepSeek-V4），2026 年拼的是"1M 用得起"：DeepSeek 的 DSA 稀疏注意力、OpenAI 的显式缓存与压缩、Anthropic 的 context compaction、各家普遍的缓存读折价（GPT-6.1 Sol 缓存读 \$0.10/M，95% 折扣）。

**3. 多模态从外挂走向原生。** 2024 年主流做法是给文本模型挂视觉塔；Llama 4 的 early fusion（2025-04）之后，Qwen3.5、DeepSeek-V4.1、Grok 5 相继转向**从零联合训练**的单一模型——视觉不再是附件，GUI 操作（OSWorld 类评测）成了新的主战场。

**4. Agent 化是 2026 年的主叙事。** 各家的更新重点从"答得更准"转向"做事更久"：computer use（Anthropic 2024-10 首创，GPT-6 Astra 登顶）、长任务上下文管理（压缩、跨窗口笔记）、程序化工具调用（GPT-5.6）、多 agent 编排（OpenAI multi-agent、Anthropic agent teams）。评测也随之从 MMLU 转向 OSWorld、Terminal-Bench、GDPval 这类"完成率"指标。

**5. 价格一年降一个数量级，开源贴身逼近。** 同等能力的价格大约每 12 个月降 5–10 倍：DeepSeek 峰谷定价（off-peak 半价）、GPT-5.6 Luna 一年降价 80%、GPT-6.1 Sol 以 1/5 价格逼近 Astra。开源侧，DeepSeek-V3.2 / V4 和 Qwen3.5 / 3.8 在主流基准上已进入闭源第一梯队身位；而 Meta 的 Llama 线在 2026 年收缩为 Muse 双轨（闭源旗舰 + 精选开源），开源领导权实质转移到了中国厂商手里。

## 各厂商文章

- **[OpenAI：GPT 系列](/models/model-lineage/openai)**——从 GPT-4o 到 GPT-6 Astra：统一路由、自适应推理与 agent 基建的两年
- **[Anthropic：Claude 系列](/models/model-lineage/anthropic)**——三档制与安全人设，从 computer use 首创到 Fable 顶配线
- **[Google：Gemini 系列](/models/model-lineage/google)**——原生多模态先行者，2026 年的 Flash 车轮战与 Gemini 4 元素命名
- **[DeepSeek：V/R 系列](/models/model-lineage/deepseek)**——MLA、R1 冲击、DSA：用架构创新换价格线的开源力量
- **[阿里：Qwen 系列](/models/model-lineage/qwen)**——从开源全家桶到 2.4T 旗舰，Gated DeltaNet 的普及者
- **[Meta：Llama → Muse](/models/model-lineage/meta-llama)**——开放权重领导者的战略转向
- **[xAI：Grok 系列](/models/model-lineage/xai-grok)**——算力堆料、超高频点版本与跳票的 Grok 5

想看被这些模型撑起来的开源基座内部结构，移步[架构解读](/models/)：[Gemma 4 31B](/models/gemma-4-31b) 与 [Qwen3.8-27B](/models/qwen3-8-27b)。
