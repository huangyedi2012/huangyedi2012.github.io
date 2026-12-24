---
slug: /google
sidebar_position: 1
title: Google：Gemini 系列
description: Gemini 系列更新路径：1M 上下文先河、原生多模态、Gemini 3 登顶、2026 年 Flash 车轮战（3.5→3.8 每月一发）与 Gemini 4 元素命名，每次更新补了什么；附 Gemma 开源线时间线（1→4）
keywords: [Gemini, Gemini 3 Pro, Gemini 3.8 Flash, Gemini 4 Argon, Deep Think, thinking_level, 原生多模态, Antigravity, Google DeepMind, Gemma, 开源模型]
---

# Google：Gemini 系列

Google 的两个行业第一：**1M 上下文**（Gemini 1.5，2024-02）和**原生多模态**（文本/图像/音频一个模型吃进来，2023 年底开始）。它也是分发最广的一条线——Gemini 3 是第一个首日进入 Gemini app 和 Search 的旗舰。2026 年这条线发生了一个结构性变化：**Pro 线断档，Flash 车轮战**——3.5 到 3.8 四个 Flash 在 4 个月内连发，代际更替则改用化学元素命名（Argon、Carbon、Hydrogen、Neon）。主线一句话：**把前沿智能塞进搜索、邮箱和手机，并且让 Flash 档便宜到可以全局替换。**

## 版本演进表

| 版本 | 发布时间 | 上下文 | 关键新增 |
| --- | --- | --- | --- |
| Gemini 1.0 | 2023-12 | 32K | 首个原生多模态旗舰（Ultra/Pro/Nano） |
| **Gemini 1.5** | 2024-02 | **1M** | MoE + 1M 上下文先河，长视频/整库代码分析 |
| Gemini 2.0 Flash | 2024-12 | 1M | Flash 档成型：速度优先 |
| Gemini 2.5 Pro | 2025-03 | 1M | thinking 预算（思考可调） |
| **Gemini 3 Pro** | 2025-11-18 | 1M | **首个登顶 LMArena 的 Google 模型**（1501）；Deep Think；`thinking_level` 取代 budget；`media_resolution`；Antigravity IDE |
| Gemini 3 Flash | 2025-12-17 | 1M | 3 代能力下放到速度档 |
| Gemini 3.1 Pro | 2026-02-19 | 1M | 核心推理升级（Deep Think 同源） |
| Gemini 3.5 Flash | 2026-05-19 | 1M | agentic / coding 长任务向，接任 `gemini-flash-latest` |
| Gemini Omni Flash | 2026-06-30 | 1M | 公共预览：视频生成与对话式剪辑 |
| Gemini 3.6 Flash / 3.5 Flash-Lite | 2026-07-21 | 1M | 更便宜、token 效率更好 |
| Gemini 3.7 Flash | 2026-08-13 | 1M | 六周内第三发 Flash |
| **Gemini 3.8 Flash** | 2026-09-02 | 1M | "最好的推理/编码 Flash"（\$0.75/\$3.75）+ **Flash Cyber** 变体 |
| **Gemini 4 Argon** | 2026-10-13 | 1M | Gemini 4 开篇：复杂编码/数学/科学最强档（\$2/\$10 起） |
| Gemini 4 Carbon | 2026-11-10 | 1M | 最强长周期项目与深度研究档 |
| Gemini 4 Hydrogen | 2026-11-12 | 1M | 全员档：免费层可用，`xhigh` 思考档 |
| Gemini 4 Neon | 2026-11-18 | 1M | 速度档：前沿智能 + 快速端到端完成 |

## 阶段一：长上下文与多模态地基（2024）

1.5 的 1M 上下文比全行业早了一年多，MoE 架构让它成本可控。2.5 系列补上 thinking。这个阶段 Google 的优势是"装得下"，短板是"跑分不顶尖"——LMArena 长期被 OpenAI、Anthropic 压着。

## 阶段二：登顶与工程化（2025-11 – 2026-02）

Gemini 3 Pro 是转折点：LMArena 1501、HLE 37.5%、GPQA Diamond 91.9%，首次在第三方榜单同时压过 GPT 与 Claude。工程侧同样重要：`thinking_level`（low/high 两档）取代思考预算、`media_resolution` 控制视觉 token 开销、thought signatures 严格校验多轮函数调用、Antigravity 作为 agentic 开发平台首日同发。3.1 Pro（2026-02）把 Deep Think 的推理升级回灌到基础模型。

## 阶段三：Flash 车轮战（2026-03 – 2026-09）

2026 年 5 月到 9 月，Google 以约 4–7 周一款的节奏连发 3.5 / 3.6 / 3.7 / 3.8 Flash，全部定位"最聪明的干活模型"：长周期软件工程、自主 agent、企业工作流。节奏快到 3.7 Flash 发布不到两个月就弃用（请求自动路由到 3.8）。同期承诺的 3.5 Pro 迟迟未发，7 月官方博客已把重心改口为"下一代 Gemini 4 预训练"。**Pro 线断档 + Flash 密集迭代，说明 Google 把注押在了"Flash 够聪明"上。**

## 阶段四：Gemini 4 与元素命名（2026-10 起）

Gemini 4 放弃数字点版本，改用**惰性气体/元素命名**：Argon（最强推理档，10/13 GA）、Carbon（长周期研究档，11/10）、Hydrogen（全员免费层档，11/12）、Neon（速度档，11/18），一个月四发。加上 Flash Cyber / carbon-cyber-permissive 等安全垂直变体，SKU 森林化程度已是全行业之最。10 月同期还有 AlphaGenome、第八代 TPU 等基础设施配套。

## 这条线在补什么

1. **分发**：首日进 Search AI Mode、Workspace、Android Studio——别家卖 API，Google 把模型铺进 30 亿人的入口；
2. **Flash 经济学**：把旗舰能力不断下放到速度档，用车轮战维持"最新"心智；
3. **视觉与视频**：文档理解（derendering 成结构化代码）、像素级 pointing、Omni Flash 视频生成，多模态工程深度仍是独门。

## 同代位置

Gemini 4 Argon / Carbon 与 GPT-6 Astra、Claude Fable 5.x 同处第一梯队，在 AIME、LiveCodeBench 等推理类榜单上保持领先身位；消费端触达无人能及。横向对比见[总览](/models/)。

## 开源线：Gemma 家族时间线

Google 与其他闭源厂商最大的不同：Gemini 之外一直养着一条开源线。分工一句话——**Gemini 负责前沿验证，Gemma 负责把验证过的配方蒸馏成小权重开源出去**，对标 Llama / Qwen，是 2026 年最热门的微调底座之一（许可为 **Gemma 条款**，非 Apache，商用需自行核对）。Gemma 的演进比 Gemini 简单，一张表讲完：

| 版本 | 时间 | 关键点 |
| --- | --- | --- |
| Gemma 1 | 2024-02 | 2B/7B 开源首代，验证"Gemini 研究下放"这条路；随后衍生 CodeGemma 等垂直变体 |
| Gemma 1.1 | 2024-04 | 同架构，指令遵循迭代 |
| **Gemma 2** | 2024-06 | 9B/27B（后补 2B）：**交错注意力**（滑窗 + 全局）与 **logit softcap** 首次登场，蒸馏自更大的教师模型——这两个签名一直活到 Gemma 4；架构细节见[专篇](/models/google/gemma2-gemini15) |
| Gemma 3 | 2025-03 | 1B/4B/12B/27B：上下文拉到 128K，**注意力比例推向 5:1、滑窗收窄至 1,024**（"全局层是瓶颈，少数就够"的论证出自这代报告），视觉编码器进同一条序列（原生多模态首次下放到开源档）；端侧变体 3n（2025-05）首创 E2B/E4B"有效参数"命名，沿用至今 |
| **Gemma 4** | 2026-07 | E2B/E4B/12B/**26B-A4B（稀疏）**/**31B（稠密旗舰）**：混合注意力推到"50 层滑窗 + 10 层全局"，softcap 原样保留；架构细节见[专篇](/models/gemma-4-31b) |

两条线之间的传送带是**蒸馏**：Gemini 在前沿验证能力（1M 上下文、原生多模态、thinking 分档），Gemma 把验证过的部件装进小模型开源。这也是为什么 Gemma 不需要单独的演进长文——它的每一步都跟着 Gemini 的前沿走，本页的 Gemini 时间线加上两篇架构专篇已经把它覆盖。

## 原文

- [Gemini 3](https://blog.google/products/gemini/gemini-3)（2025-11-18）与 [开发者博客](https://blog.google/technology/developers/gemini-3-developers)、[模型卡](https://deepmind.google/models/model-cards/gemini-3-pro)
- [Gemini 3.1 Pro](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-pro)（2026-02-19）
- [3.6 Flash / 3.5 Flash-Lite](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-6-flash-3-5-flash-lite-3-5-flash-cyber)、[3.8 Flash](https://blog.google/innovation-and-ai/models-and-research/gemini-models/3-8-flash-and-3-8-flash-cyber)
- [Gemini 4 Argon](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-argon)（2026-10-13）、[4 Hydrogen](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-Hydrogen/)（2026-11-12）
- [Gemini API changelog](https://ai.google.dev/gemini-api/docs/changelog) 与 [模型生命周期表](https://docs.cloud.google.com/gemini/platform/models/model-versions)（日期与弃用记录）
