---
sidebar_position: 0
slug: /
title: 总览与演进路径
description: 基座模型总览与演进路径——新一代、点版本、变体、产品层更新四种"更新"怎么区分，2022–2026 跨厂商大事记，机制演化导读，以及各厂商的演进与架构深度解读入口
keywords: [大模型版本演进, 架构解读, GPT, Claude, Gemini, DeepSeek, Qwen, Llama, Grok, 技术报告, MoE, MLA, RoPE]
---

# 总览与演进路径

:::note[信息时效]
大模型迭代极快，本文信息截至 **2026 年 12 月**。各版本的准确时间、价格与能力描述以各厂商官方公告为准，每篇厂商文章末尾附了官方来源。
:::

这个主题回答两个问题：**主流大模型各自是怎么一步步演进过来的，每次更新补了什么**；以及**这些模型内部是怎么设计的，每个机制从哪来**。本页是总览——先讲清"更新"的四种含义，给一张跨厂商大事记，再用一张表串起机制演化；下面按厂商分目录，每个目录里是它的演进路径与架构解读。

## 怎么读"更新"：四种类型

厂商的发布节奏里混着四种完全不同量级的"更新"，混在一起读容易把 SKU 扩张误读成能力跃迁：

1. **新一代（代际）**：推倒重训，能力跨档。如 GPT-4 → GPT-5、Gemini 2.5 → 3、Claude 4 → 5。间隔通常半年以上。
2. **点版本**：同代内的能力升级，训练配方迭代但架构血缘不变。如 GPT-5.1 → 5.2、Claude Opus 4.5 → 4.6、Gemini 3 → 3.1。2026 年起点版本周期缩短到 4–8 周，**点版本的累计变化常常超过一次代际更替**。
3. **变体（SKU 分档）**：同一个模型家族按速度/价格切分——OpenAI 的 Pro / Instant / mini / nano，Anthropic 的 Opus / Sonnet / Haiku，Google 的 Pro / Flash / Flash-Lite，OpenAI 2026 年中的 Sol / Terra / Luna。**变体不是新能力，是同一个能力梯队的价格表。**
4. **产品层更新**：不改脑子、改手脚——工具调用、computer use、记忆、prompt 缓存、上下文压缩、多 agent 编排。这类更新对体感的影响常常超过跑分提升，却是大表里最容易被漏掉的一行。

判断一个发布值不值得关注，先问：它是哪一类？点版本 + 产品层更新的组合（比如 Opus 4.6 的 1M 上下文 + agent teams）往往比一次纯代际更替更能改变使用方式。

## 跨厂商大事记（2022–2026）

只放代际级里程碑，细节见各厂商文章。

| 时间 | 事件 |
| --- | --- |
| **2022-11-30** | **ChatGPT 上线**：5 天 100 万用户、2 个月月活破亿——大模型从圈内技术变成全民话题，全行业竞赛由此发令 |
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

## 机制演化导读

架构文章按厂商分目录了，但机制是跨厂商流动的。这张表按"问题 → 解法演化"串起各篇，想按时间线读架构就顺着它走（侧边栏按厂商分组，顺序与下表时间线不同，按需跳读即可）：

| 问题 | 演化路线 | 在哪篇讲 |
| --- | --- | --- |
| 位置怎么编码 | 绝对学习式（GPT-3） → **RoPE**（LLaMA） → 缩放外推（Llama 3 的 8K→128K、Gemini 1.5 的 1M） | [GPT-3](/models/openai/gpt3-incontext) → [LLaMA](/models/meta/llama) |
| 注意力怎么省 | 交替稀疏（GPT-3） → **滑动窗口**（Mistral） → 局部/全局交错（Gemma 2/4 的滑窗+全局混合） | [Mistral](/models/mistral) → [Gemma 2/Gemini 1.5](/models/google/gemma2-gemini15) → [Gemma 4](/models/gemma-4-31b) |
| KV cache 怎么压 | 全量 → **GQA**（LLaMA-2/Mistral） → **MLA 低秩压缩**（DeepSeek-V2） → 固定循环状态（Qwen3.8 的 GDN）/ 稀疏索引（DSA） | [LLaMA](/models/meta/llama) → [DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3) → [Qwen3.8](/models/qwen3-8-27b) |
| FFN 怎么变便宜 | 稠密 4× → **稀疏 MoE**（Mixtral） → 细粒度专家 + 共享专家（DeepSeek-V3） | [Mixtral](/models/mistral) → [DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3) |
| 训练怎么稳 | Post-LN（原版 Transformer） → **Pre-LN**（GPT-2） → **RMSNorm**（LLaMA） → **softcap / QK-Norm**（当代 attention 稳定化） | [GPT-3](/models/openai/gpt3-incontext) → [LLaMA](/models/meta/llama) → [Gemma 4](/models/gemma-4-31b) |
| 能力怎么来 | ICL 涌现（GPT-3） → RLHF 对齐（InstructGPT/Llama 2） → 纯 RL 推理（R1） → 蒸馏下放（Gemma 2） | [GPT-3](/models/openai/gpt3-incontext) → [LLaMA](/models/meta/llama) → [Gemma 2](/models/google/gemma2-gemini15) |
| 输出端 | 逐 token 自回归 → **MTP 多 token 预测**（DeepSeek-V3 / Qwen3.5） | [DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3) → [Qwen3.8](/models/qwen3-8-27b) |

## 各厂商目录

每个目录 = 该厂商的演进路径 + 架构解读。Anthropic 与 xAI 至今没有公开架构技术报告，目录暂只有演进一篇。

- **[OpenAI](/models/openai)**——[GPT 系列更新路径](./openai/gpt-lineage.md)（GPT-4o → GPT-6 Astra）· [GPT-3 架构](./openai/gpt3-incontext.md)
- **[Anthropic](/models/anthropic)**——[Claude 系列更新路径](./anthropic/claude-lineage.md)（computer use 首创 → Opus 5.5 / Fable 顶配线）
- **[Google](/models/google)**——[Gemini 系列更新路径](./google/gemini-lineage.md)（Flash 车轮战、元素命名与 Gemma 开源线）· [Gemma 2 与 Gemini 1.5 架构](./google/gemma2-gemini15.md) · [Gemma 4 31B 架构](./google/gemma-4-31b.md)
- **[DeepSeek](/models/deepseek)**——[V/R 系列更新路径](./deepseek/deepseek-lineage.md)（R1 冲击 → DSA → V4）· [V2/V3 架构](./deepseek/deepseek-v2-v3.md)（MLA / 细粒度 MoE / MTP）
- **[Qwen（阿里）](/models/qwen)**——[Qwen 系列更新路径](./qwen/qwen-lineage.md)（Qwen3-Next 试验田 → 2.4T 旗舰）· [Qwen3.8-27B 架构](./qwen/qwen3-8-27b.md)（GDN 线性注意力）
- **[Meta](/models/meta)**——[Llama → Muse 更新路径](./meta/llama-muse-lineage.md)（开源王朝终结与双轨转向）· [LLaMA 系列架构](./meta/llama.md)（现代默认配方）
- **[Mistral AI](/models/mistral)**——[Mistral 7B 与 Mixtral](./mistral/mistral-mixtral.md)（SWA 与开源 MoE，演进+架构合一篇）
- **[xAI（Grok）](/models/xai)**——[Grok 系列更新路径](./xai/grok-lineage.md)（算力堆料与跳票的 Grok 5）

这些基座之上长出了大量垂直应用模型；实践侧的案例可参考[开源复现综述](/jev/open-source/overview)。
