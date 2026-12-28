---
sidebar_position: 1
title: 蒸馏路线综述
description: 从教师概率分布蒸馏的五份配方——GLiDE（论文级架构与公式）、kudhab（从 Karpo 两阶段 KL 蒸馏）、Perplexity Decider（27B 全参微调 + flash 蒸馏）、THX-02（五阶段蒸馏公式全公开）、AutoTrust JEV 家族（JEV-9B 到 Decider-Pro-27B），数据效率最高的路线
keywords: [蒸馏, 知识蒸馏, KL, RPS, GLiDE, kudhab, Perplexity Decider, THX-02, JEV-9B, AutoTrust-Decider-Pro-27B, AutoTrust]
---

# 蒸馏路线综述

教师不给标签，给**完整概率分布**——学生用 KL/RPS 去贴教师的分布。数据效率是四条训练路线里最高的，前提是有一个值得学的教师：

| 方案 | 教师 | 学生 / 成本 | 亮点 |
| --- | --- | --- | --- |
| [GLiDE](./glide.md) | 推理教师池（多教师池化） | 论文（arXiv 2611.26509） | 混合骨干双向化 + 255 路读出头的完整架构与公式；0.3×CE + 0.7×KL 损失；免参数循环深度 |
| [kudhab](./kudhab.md) | Karpo Decision 31B（0.4.1 榜单 =2） | 31B，Decision Index 73.04（并列 =2） | Gemma 4 31B + 冻结选项码读出；两阶段 KL 蒸馏 + 4 学生权重平均；Apache-2.0 |
| [Perplexity Decider](./perplexity-decider.md) | 主模型 27B 全参微调（flash 版从 27B 蒸馏） | v1.3 27B（gated） | Qwen3.8-27B 全参微调 + 255 行 readout、非因果 full-attention；训练细节未完整公开；0.4.1 榜单 =7 |
| [AutoTrust JEV 家族](./autotrust-decider-mini-9b.md) | Jev 1.13 官方输出分布 | JEV-9B：40.2M 可训练（B200 3 小时）；Pro-27B：108.9M（9.2 小时） | 同一套 Blocks of Experts 配方两代落地（24-slot 头 + KL + 0.5×RPS）；27B Pro 保 HumanEval 78.0%；榜上 =7 的 Pro-Vision-27B v1.1 是 d3 底座变体；Apache-2.0 |
| [THX-02（HAL-X）](./thx02.md) | 27B 教师决策模型 API（五阶段蒸馏） | 4.5B + 60M think adapter | 损失公式级公开：log score + ½ 球面评分 + RPS + KL 锚，每阶段 WiSE-FT 插值；自带免费官方 API；Apache-2.0，未上榜 |

**选这条路的两种起手**：官方 Jev 的 API 输出就是现成教师（JEV-9B 路数，几乎零成本起步）；开源榜单头部模型的输出分布也可以当教师（kudhab 路数，学生从 Karpo 蒸馏后同样进入 =2 组，是"青出于蓝"的案例）。
