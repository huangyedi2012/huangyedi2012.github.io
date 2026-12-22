---
sidebar_position: 6
title: 阿里：Qwen 系列
description: Qwen 系列更新路径：开源全家桶、Qwen3 混合思考、Qwen3-Next 线性注意力试验田、Qwen3.5 原生多模态到 Qwen3.8-Max 2.4T 开源旗舰，每次更新补了什么
keywords: [Qwen, Qwen3, Qwen3.5, Qwen3.8-Max, Qwen3-Next, Gated DeltaNet, 线性注意力, MoE, 原生多模态, 开源模型]
---

# 阿里：Qwen 系列

Qwen 是全球微调生态最大的开源家族，也是**线性注意力混合架构的普及者**。它有一个独门打法：每代旗舰之前先发一个 **"Next" 试验田**——Qwen3-Next（2025-09）试 Gated DeltaNet 混合注意力，Qwen3.8-Flash-Next（2026-08）试 GDN + QSA 稀疏注意力，社区先啃架构，下一代全系铺开。这条线的主线一句话：**把最激进的架构先开源出去验证，再把验证过的架构做成全家桶。**

## 版本演进表

| 版本 | 发布时间 | 上下文 | 关键新增 |
| --- | --- | --- | --- |
| Qwen / 1.5 / 2 / 2.5 | 2023-08 – 2024-09 | 128K | 开源全家桶成型：0.5B–72B、base/instruct 双版本 |
| Qwen2.5-Max | 2025-01 | 1M | 首个 MoE 闭源旗舰 |
| **Qwen3** | 2025-04 | 128K | 全系**混合思考**（一个模型可开关思考）；0.6B–235B-A22B 八档全开源，Apache-2.0 |
| Qwen3-Coder | 2025-07 | 256K | 编码垂直线（480B-A35B） |
| **Qwen3-Next-80B-A3B** | 2025-09 | 256K | **试验田**：Gated DeltaNet 线性注意力 + full attention 混合（约 3:1），3B 激活跑旗舰级 |
| Qwen3-Max | 2025-09 | 256K | 万亿级参数闭源旗舰 |
| **Qwen3.5-397B-A17B** | 2026-02-13 | 256K（托管 1M） | **原生多模态**（从零联合训练文本/图像/UI 截图）+ GDN 混合架构 + MoE + **MTP**；201 种语言、25 万词表 |
| Qwen3.5 中型系列 | 2026-02-25 | 800K–1M | 35B-A3B / 122B-A10B（MoE）、27B（稠密）：4-bit 量化近无损，32GB 消费卡跑 1M 上下文 |
| Qwen3.6 / 3.7 | 2026 春 | 1M | GDN 架构全系铺开的过渡代（3.7-Plus 为托管主力） |
| **Qwen3.8-Max** | 2026-08-03 | **1M** | **2.4T/95B，Max 级首次开源**（8/12）；OSWorld-Verified 86.1 第一；配套千问办公（QwenWork） |
| Qwen3.8-27B | 2026-08-14 | 30K 级 | 稠密 27B（48 GDN + 16 full attention），Apache-2.0，微调生态主力——见[架构解读](/models/qwen3-8-27b) |
| **Qwen3.8-Flash-Next** | 2026-08-26 | 1M | **试验田**：GDN + **QSA 稀疏注意力**、N-gram embedding、6B 激活；官方明示即 **Qwen4 预览** |

## 阶段一：开源全家桶（2023–2024）

从 Qwen 到 Qwen2.5，策略是"每个尺寸都有、每个都开源"：0.5B 到 72B、base 与 chat 双版本、多语言与长上下文持续补齐。这一阶段它赢得的不是跑分，而是**微调社区的默认底座**地位——大量 2024–2025 年的垂直模型骨干都是 Qwen2.5。

## 阶段二：混合思考与试验田机制（2025）

Qwen3 全系引入可开关的思考模式，并一次开源八档尺寸。9 月的 Qwen3-Next 是这条线最有远见的发布：把当时还很激进的 Gated DeltaNet 线性注意力做成"48 层 GDN + 16 层 full attention"的混合结构，用 3B 激活做出旗舰级效果。社区花半年时间消化了训练和服务工程（flash-linear-attention 等库成熟），为 3.5 全系铺路。同期闭源的 Qwen3-Max 探明万亿参数的规模上限。

## 阶段三：原生多模态（2026 上半年）

Qwen3.5 放弃了"文本模型 + 挂视觉塔"的老路，从预训练就联合文本、图像、视频、UI 截图训练——视觉推理进了底层表征，GUI 操作（填表单、跨应用流程）成为产品能力。架构上是 Qwen3-Next 那套 GDN + MoE 的放大版（397B-A17B），加上为投机解码准备的 MTP 头。两周后中型系列把 1M 上下文带进消费级显卡（4-bit 量化近无损）。

## 阶段四：2.4T 开源旗舰（2026 下半年）

Qwen3.8-Max 把 MoE 推到 2.4T/95B，并且**第一次开源 Max 级权重**（自定义协议：超大规模使用需授权；27B 则保持 Apache-2.0）。发力和 DeepSeek-V4 撞在同一周：Qwen3.8 主打 coding 与真实专业任务（Cowork，数百种任务的真实环境 RL），OSWorld（电脑操作）86.1 分居主流模型首位，配套的千问办公把模型直接产品化。8 月底的 Qwen3.8-Flash-Next 再度提前放出 Qwen4 的架构预览（GDN + QSA + N-gram embedding，训练成本约为同期的 1/9），延续"Next 试错、全系跟进"的节奏。

## 这条线在补什么

1. **架构先行**：线性注意力（GDN）与稀疏注意力（QSA）都是先在 Next 型号上开源验证，再全系铺开——开源社区成了它的架构测试网；
2. **多模态原生 + Agent**：从"能看图"到"能操作软件"，与全行业的 agent 主线同频；
3. **开源梯度**：27B 稠密（Apache-2.0，微调主力）+ MoE 旗舰（大厂自部署）+ 托管 Max（闭源）的三层结构，把商用门槛降到最低。

## 同代位置

2026 年开源第一梯队是 Qwen3.8-Max、DeepSeek-V4-Pro、Kimi K3；Qwen3.8 在第三方 Arena 榜单位居 Claude 之后的第一梯队。想自己微调，从 27B 起步，架构细节见[Qwen3.8-27B 架构解读](/models/qwen3-8-27b)；与滑窗路线的 [Gemma 4 31B](/models/gemma-4-31b) 的对比也在那篇里。横向对比见[总览](/models/model-lineage)。

## 原文

- [Qwen3.5 发布](https://qwen.ai/blog?id=qwen3.5)（2026-02-13）与 [Alibaba 公告](https://www.alibabagroup.com/en-US/document-1960233590314762240)（2026-02-16）
- [Qwen3.8-Max](https://qwen.ai/blog?id=qwen3.8)（2026-08-03）与 [Alibaba Cloud 新闻稿](https://www.alibabacloud.com/en/press-room/alibaba-unveils-qwen3-8-max)
- [Qwen3.8-Flash-Next](https://qwen.ai/blog?id=qwen3.8-flash-next)（2026-08-26）
- [QwenLM/Qwen3.8](https://github.com/QwenLM/Qwen3.8)（权重与时间线）
