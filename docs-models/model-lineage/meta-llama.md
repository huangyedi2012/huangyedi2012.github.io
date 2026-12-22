---
sidebar_position: 7
title: Meta：Llama → Muse
description: Meta 模型更新路径：Llama 开源王朝、Llama 4 原生多模态 MoE、Llama 线 2026 年终结与 Muse 家族接棒（闭源旗舰 + 精选开源双轨），每次更新补了什么
keywords: [Llama, Llama 4, Llama 3, Muse, Muse Spark, Muse Glimmer, Meta Superintelligence Labs, 开源模型, early fusion]
---

# Meta：Llama → Muse

Meta 是这条时间线上唯一一家**主动终结了自己旗舰产品线**的厂商。2023–2025 年，Llama 定义了"开源大模型"——Llama 2 教会行业什么叫可商用开源权重，Llama 3 证明开源能逼近闭源。但 Llama 4 的口碑失速、政策收紧与组织重组，让 2026 年 4 月 Llama 线正式停更，接棒的是 **Muse** 家族：闭源旗舰 + 精选开源的双轨结构。这条线的主线一句话：**从"开源改变世界"到"开源是分发策略之一"。**

## 版本演进表

| 版本 | 发布时间 | 上下文 | 关键新增 |
| --- | --- | --- | --- |
| Llama 1 | 2023-02 | 2K | 研究许可开源，权重泄露反而引爆社区 |
| **Llama 2** | 2023-07 | 4K | **首个可商用开源大模型**，Apache 式授权催生微调生态 |
| Llama 3 / 3.1 | 2024-04 / 07 | 8K → **128K** | 3.1 的 405B 第一次让开源摸到闭源旗舰水平 |
| Llama 3.2 / 3.3 | 2024-09 / 12 | 128K | 3.2 补视觉（11B/90B）与端侧（1B/3B）；3.3 用 70B 达 405B 水平 |
| **Llama 4 Scout** | 2025-04-05 | **10M** | MoE（17B 激活/16 专家，109B 总）+ **early fusion 原生多模态**，单张 H100 可跑 |
| Llama 4 Maverick | 2025-04-05 | 1M | 128 专家（400B 总），主打性价比与图像 grounding |
| Llama 4 Behemoth | 预告，未发布 | — | ~2T/288B 教师模型，**最终难产** |
| Muse Spark（闭源） | 2026-04-08 | 1M | Meta Superintelligence Labs 开线，代号 Avocado，闭源 |
| Muse Glimmer 30B | 2026-08-10 | 256K | 开源回归第一弹，**Apache-2.0** |
| Muse Spark 1.3 | 2026-09-02 | 1M | 闭源旗舰迭代，官方推荐新项目起点 |
| Muse Wonder | 2026-10-12 | 1M | 闭源 agent / coding 特化（预览） |
| **Muse Spark Open** | 2026-10-15 | **1M** | 开放权重旗舰：**816B/42B MoE、原生文本/图像/音频/视频、思考常开** |
| Muse Ember | 2026-11-09 | 256K | 最小最便宜的 API 档 |
| Muse Glimmer 1.5 | 2026-12-18 | 256K | Apache-2.0 小模型迭代 |

## 阶段一：开源王朝（2023–2024）

Llama 2 的意义不在模型本身，而在于它把"可下载权重"变成一种商业模式：微调服务、推理框架、量化生态都围着它长出来。Llama 3.1 405B（2024-07）是王朝顶点——开源模型第一次在同一张表上和 GPT-4o、Claude 3.5 正面比较。Meta 的算盘是用开源换生态位：全世界的应用跑在 Llama 上，等于 Meta 定义了应用层的地基。

## 阶段二：Llama 4 的豪赌与失速（2025）

Llama 4（2025-04）技术上是激进的：全系 MoE、early fusion 原生多模态、Scout 的 10M 上下文（当时行业最大）。但发布方式埋了雷——用实验性 chat 版刷 LMArena 榜单被社区抓包，公开道歉撤榜；Behemoth 预告后始终未交付。2025 年 4 月之后 **Llama 一整年没有新版本**，开发者被迫流向 Qwen、Gemma 和 DeepSeek。

## 阶段三：Llama 线终结，Muse 双轨（2026）

2026-04-08，重组后的 Meta Superintelligence Labs 发布闭源的 Muse Spark，Llama 线实质终结（官方页面至今仍标 Llama 4 为最新）。新策略是清晰的双轨：

- **闭源线**：Muse Spark / Wonder 走 API 收钱，模型能力不再白送；
- **开源线**：精选投入——小模型（Glimmer 系列，Apache-2.0）和旗舰开放权重（Spark Open，自定义 Muse Model License）。Spark Open 的 816B/42B、原生全模态、1M 上下文配置是给"自部署大客户"的，授权条款比 Llama 时代严格。

## 关于"Llama 5"

截至 2026-12，**Meta 从未官方宣布或发布过名为 Llama 5 的模型**——开发者门户、Hugging Face 组织、官方博客均无记录，社区里流传的各种"Llama 5 已发布"消息多为讹传（有媒体已公开更正）。2026-12 有第三方披露一份标注 Llama 5 的技术报告（1.2T/164B，宣称 2027-01 开放权重），但**未获 Meta 官方渠道确认**，可信度存疑。换句话说：这条产品线的名字可能已经死了，也可能在为下一次回归蓄力——两种说法都只能等官方。

## 这条线在补什么

1. **多模态原生**：Llama 4 的 early fusion 是行业分水岭，此后 Qwen3.5、DeepSeek-V4.1 相继跟进；
2. **端侧与梯度**：1B/3B 端侧小模型的传统延续到了 Glimmer 线；
3. **开源的边界重划**：Meta 用 2026 年的行动回答了"开源到底换来了什么"——生态影响力保留（Apache-2.0 小模型），核心资产（旗舰权重）收回。

## 同代位置

Muse Spark Open 是 2026 年最大的开放权重模型之一（816B），但开源心智份额已被 Qwen3.8、DeepSeek-V4 和 Kimi K3 分食。横向对比见[总览](/models/model-lineage)。

## 原文

- [The Llama 4 herd](https://ai.meta.com/blog/llama-4-multimodal-intelligence)（2025-04-05）与 [模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Introducing Muse Spark](https://about.fb.com/news/2026/04/introducing-muse-spark-meta-superintelligence-labs/)（2026-04-08）
- [Meta developer portal](https://dev.meta.ai/llama)（当前模型阵容）与 [Llama 5 状态考据](https://felloai.com/llama-5)（2026-11）
