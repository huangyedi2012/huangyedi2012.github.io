---
slug: /openai
sidebar_position: 1
title: OpenAI：GPT 系列
description: GPT 系列更新路径：GPT-4o 全模态、o1 推理范式、GPT-5 统一路由到 GPT-6 Astra 的 computer use 前沿，每次更新补了什么、自适应推理与 agent 基建怎么搭起来
keywords: [GPT-5, GPT-5.2, GPT-5.6, GPT-6 Astra, o1, Codex, 自适应推理, computer use, programmatic tool calling, OpenAI]
---

# OpenAI：GPT 系列

OpenAI 的产品线是行业节奏的定义者：2024-09 的 o1 定义了"推理模型"范式，2025-08 的 GPT-5 定义了"统一路由"，2026 年的 GPT-5.6 / GPT-6 定义了 **agent 基建**（程序化工具调用、跨窗口上下文、多 agent 编排）。这条线的技术主线一句话：**把"会聊天"升级成"会用电脑完成长任务"，并且让每一次思考都花在刀刃上。**

## 版本演进表

| 版本 | 发布时间 | 上下文 | 关键新增 |
| --- | --- | --- | --- |
| GPT-3.5 / **ChatGPT** | 2022-11-30 | 4K | InstructGPT 的 RLHF 配方 + 对话界面：**5 天百万用户、2 个月破亿**，行业竞赛的发令枪 |
| GPT-4 | 2023-03 | 8K→32K | 首个强推理闭源旗舰；多模态设计 |
| GPT-4 Turbo | 2023-11 | 128K | GPTs、vision、JSON 模式 |
| GPT-4o | 2024-05 | 128K | **omni 全模态**：文本/图像/音频单模型端到端，实时语音 |
| o1 | 2024-09 | 128K | **推理范式开启**：长思维链 + RL，"先思考再回答"成为产品 |
| GPT-4.1 / mini / nano | 2025-04 | **1M** | API 工程向：指令遵循、长上下文，首次把 1M 下放到小模型 |
| o3 | 2025-04 | 200K | 推理成本大降，工具调用进思维链 |
| **GPT-5** | 2025-08 | 400K | **统一路由**：一个模型自动在 Instant / Thinking / Pro 间切换 |
| GPT-5.1 | 2025-11-12 | 400K | **自适应推理**（按题难度分配思考）、`none` 档、`apply_patch` / shell 工具、24h prompt 缓存 |
| GPT-5.2 | 2025-12-11 | 400K | `xhigh` 推理档、推理摘要精简、**上下文压缩（compaction）**、电子表格与前端 UI |
| GPT-5.3-Codex / Spark | 2026-02 | 400K | 编码专用线并档：长任务 agentic coding，Codex 桌面端 |
| GPT-5.4 / Pro / mini / nano | 2026-03 | 400K | 专业工作向 + 全尺寸梯队补齐 |
| GPT-5.5 | 2026-04-23 | **1M** | 内置 computer use、hosted shell、Skills、MCP；同能力下 token 用量显著下降 |
| GPT-5.6 Sol / Terra / Luna | 2026-07-09 | 1M | **三档制**；**程序化工具调用**（写代码编排工具）、显式缓存、**跨轮持久推理**、`max` 档、multi-agent beta |
| **GPT-6 Astra** | 2026-09-03 | 1M | **computer use 前沿**：FrontierMath Tier 4 98%、ARC-AGI-3 99.9%；Codex **跨窗口笔记** |
| GPT-6 Sol / Luna / 6.1 Sol | 2026-09-22/29 | 1M | Astra 的能力下放：6.1 Sol 以 **1/5 价格**逼近 Astra，缓存读 \$0.10/M（95% 折扣） |

## 阶段一：对话与全模态（2022-11 – 2024）

ChatGPT 把 GPT-3.5 的 RLHF 配方装进对话界面，让"能用"第一次变成"好用"——行业格局从这一刻改写。GPT-4 时代的主线是"更像人"：更长的上下文、更稳的指令遵循，直到 4o 把文本/图像/音频收进一个端到端模型，语音助手才第一次有产品级的延迟。这一阶段的关键词是**模态**，能力提升主要来自规模与数据工程。

## 阶段二：推理范式（2024-09 – 2025）

o1 证明"测试时多算"能换能力，o3 把成本压到可用区间。2025-08 的 GPT-5 把推理和对话两条产品线合并：一个模型靠路由自动决定想多久。**这是这条线第一次把"效率"变成一等公民**——用户不再选模型，系统替你选。

## 阶段三：agent 基建密集期（2025-11 – 2026-09）

GPT-5 之后的 10 个月里没有代际更替，只有 5.1 → 5.6 六个点版本，但每一个都在补 agent 的地基：

- **5.1**：思考预算自适应 + 代码工具（apply_patch / shell）——模型开始"动手改文件"；
- **5.2**：compaction——长任务上下文满了先压缩，agent 会话从小时级到天级；
- **5.5**：1M 上下文 + 内置 computer use / Skills / MCP——工具生态标准化；
- **5.6**：三档 SKU（Sol/Terra/Luna）+ **程序化工具调用**（确定性编排移出模型上下文）+ 跨轮持久推理 + multi-agent 编排。7 月底 Luna 直接降价 80%，把"agent 太贵"的最后一道门槛打掉。

这段时期的规律很明显：**能力提升让位于可靠性提升**——同样的任务，token 用量更少、出错率更低、跑得更久。

## 阶段四：computer use 时代（2026-09 起）

GPT-6 Astra 把前沿从"写代码"推到"操作电脑"：填表、记日程、装软件排障、按模板产出文档/表格/PPT。Codex 引入**跨窗口笔记**——上下文满了不再把历史压成一段摘要，而是保留可检索的笔记，解决了 compaction "压掉为什么失败"的老问题。随后 Sol/Luna（9/22）和 6.1 Sol（9/29）在一个月内把 Astra 的能力打到 1/5 价格，节奏已经和硬件行业的 tick-tock 类似。

## 这条线在补什么

1. **效率**：自适应推理、缓存、压缩、程序化编排，全都在回答同一个问题——agent 跑 10 小时怎么不烧钱；
2. **可靠性**：长任务不跑偏、幻觉率下降（5.5 Instant 高风险场景幻觉 -52.5%）、对齐测试覆盖"谎报完成"；
3. **价格梯队**：Pro / mini / nano、Sol / Terra / Luna，用 SKU 把同一个能力梯队铺满价格带。

## 同代位置

2026-09 的第一梯队是 GPT-6 Astra、Claude Opus 5.5 / Fable 5.x、Gemini 4、Grok 4.7 的多强格局；OpenAI 的差异化在 computer use 与 agent 工具链的完整度。横向对比见[总览](/models/)。

## 原文

- [Introducing GPT-5.1](https://openai.com/index/gpt-5-1/) / [for developers](https://openai.com/index/gpt-5-1-for-developers/)（2025-11）
- [Introducing GPT-5.2](https://openai.com/index/introducing-gpt-5-2/)（2025-12）、[GPT-5.3-Codex](https://openai.com/index/introducing-gpt-5-3-codex/)（2026-02）
- [Introducing GPT-5.5](https://openai.com/index/introducing-gpt-5-5/)（2026-04）、[GPT-5.6](https://openai.com/index/gpt-5-6/) 与 [builder's guide](https://openai.com/index/builders-guide-to-gpt-5-6/)（2026-07）
- [GPT-6 Astra](https://openai.com/index/gpt-6-astra/)（2026-09）、[GPT-6 Sol and Luna](https://openai.com/index/introducing-gpt-6-sol-and-luna/)、[GPT-6.1 Sol](https://openai.com/index/introducing-gpt-6-1-sol/)
- [OpenAI API changelog](https://developers.openai.com/api/docs/changelog)（各 API 日期与价格）
