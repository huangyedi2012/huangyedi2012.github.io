---
slug: /deepseek
sidebar_position: 1
title: DeepSeek：V/R 系列
description: DeepSeek 更新路径：MoE+MLA 性价比、R1 推理冲击、DSA 稀疏注意力、思考融入工具调用，到 V4 的 1M 上下文与峰谷定价，每次更新补了什么
keywords: [DeepSeek, DeepSeek-V3, R1, V3.2, DSA, DeepSeek Sparse Attention, V4, MLA, 推理模型, 开源大模型]
---

# DeepSeek：V/R 系列

DeepSeek 是开源阵营的旗手，也是唯一一家**用架构创新直接换价格线**的厂商：V2 的 MLA（多头潜在注意力）把 API 价格打到行业零头，R1 证明纯 RL 能训出推理能力，V3.2 的 DSA（稀疏注意力）把长上下文成本再砍一半以上，V4 把 1M 上下文做成"平价品"。这条线的主线一句话：**同样的智能，结构上就要比别人便宜一个数量级。**

## 版本演进表

| 版本 | 发布时间 | 上下文 | 关键新增 |
| --- | --- | --- | --- |
| V2 | 2024-05 | 128K | **MoE + MLA**：API 价格降到行业 1/10 量级 |
| V3 | 2024-12 | 128K | 671B/37B MoE + **MTP 多 token 预测**，2048 卡 H800 训完 |
| **R1** | 2025-01-20 | 128K | **纯 RL（无 SFT 冷启动）推理模型**，MIT 协议开源，引发全行业 API 价格战 |
| V3.1 / Terminus | 2025-08 | 128K | **混合思考模式**（思考/非思考一体），agent 能力起步 |
| V3.2-Exp | 2025-09 | 128K | **DSA 稀疏注意力**实验版，API 价格再降 50%+ |
| **V3.2 / Speciale** | 2025-12-01 | 128K | **思考融入工具调用**（首个思考/非思考双模式工具调用）；Speciale 拿 IMO/CMO/ICPC/IOI 四金 |
| **V4 Preview** | 2026-04-24 | **1M** | V4-Pro（1.6T/49B）+ V4-Flash（284B/13B）；华为 Ascend 联合验证；兼容 OpenAI/Anthropic 双协议 |
| V4-Flash-0731 | 2026-07-31 | 1M | 公测重训：agent 增强、原生 Responses API（适配 Codex） |
| **V4-Pro GA** | 2026-08-13 | 1M | effort 三档（low/high/max）、**峰谷定价**（off-peak 半价） |
| V4.1-Flash | 2026-09-10 | 1M | 新架构家族最小款：**原生视觉**、552B、价格下调 |
| V4.1-Flash-1017 | 2026-10-17 | 1M | 迭代版 + 自家搜索 API |

## 阶段一：性价比立身（2024）

V2 把 MLA 用到生产——KV cache 压缩一个数量级，API 定价直接进入"别人零头"区间。V3 加上 MTP 和 FP8 训练，用被禁运的 H800 集群训出 671B 旗舰，工程论文本身就是一次行业地震。

## 阶段二：R1 冲击（2025 年初）

R1 只用 RL + 少量冷启动数据就复现了 o1 级推理，且权重 MIT 开源。行业后果有三：API 价格战全面爆发、"推理模型"成为各家标配、"开源追平闭源"从口号变成事实。R1 之后，"思考"被并回主线——V3.1 开始一个模型双模式，不再维护独立的 R 系列。

## 阶段三：DSA 与 agent（2025 下半年）

V3.2 是架构层最重要的一步：**DSA（DeepSeek Sparse Attention）** 用轻量索引器选 top-k 相关 token，把长序列注意力从 O(L²) 降到 O(L·k)。128K 序列下 prefill 成本从 \$0.70/M 降到 \$0.20/M。产品侧，V3.2 成为**首个把思考融进工具调用的 DeepSeek 模型**（思考中可以边想边调工具），配合 1800+ 合成环境、85k+ 复杂指令的 agent 训练数据，开源模型首次在 agent 评测上追平闭源第一梯队。Speciale 变体则把推理推到极致——IMO 2025 金牌，开源模型第一次。

另一个值得注意的数字：**RL 后训练算力超过预训练的 10%**，比两年前的约 1% 高出一个数量级，标志着投入重心已从预训练转向后训练。

## 阶段四：V4 的 1M 普惠（2026）

V4 Preview 把 1M 上下文做成全家族标配（Pro 1.6T/49B、Flash 284B/13B），并首次在华为 Ascend NPU 上验证了细粒度专家并行——推理路径跨算力平台，开源权重仍在 NVIDIA 工具链（MegaMoE / DeepGEMM）。之后三个月节奏：Flash 公测重训（7/31）→ Pro GA + effort 三档 + **峰谷定价**（8/13）→ V4.1-Flash 原生视觉 + 降价（9/10）→ 1017 迭代（10/17）。`deepseek-chat` / `deepseek-reasoner` 两个旧名字于 7 月退役，产品线彻底收敛到 V4 家族。

## 这条线在补什么

1. **架构效率**：MLA → MTP → DSA，每一代都有一个能写进论文的结构创新，而不是纯堆数据；
2. **开源的定价权**：把闭源第一梯队的能力以零头价格开源，逼全行业降价；
3. **推理 × 工具**：从"会想"到"边想边干活"，Speciale 负责竞赛天花板，V3.2/V4 负责日常可用。

## 同代位置

V4-Pro 与 Qwen3.8-Max 同为开源第一梯队，在 Agent 类评测上经常是开源最高分；价格仍是全场最低档。横向对比见[总览](/models/)。

## 原文

- [DeepSeek-V3.2 发布](https://deepseek.com/en/news/deepseek-v3-2)（2025-12-01）与 [技术报告](https://arxiv.org/html/2512.02556)
- [DeepSeek-V4 Preview](https://deepseek.com/en/news/v4-preview)（2026-04-24）与 [V4 论文](https://arxiv.org/html/2606.19348)
- [V4-Pro GA](https://api-docs.deepseek.com/news/news260813)、[V4.1-Flash](https://api-docs.deepseek.com/news/news260910)、[Change Log](http://api-docs.deepseek.com/updates)
