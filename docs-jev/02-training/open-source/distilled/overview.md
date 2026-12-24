---
sidebar_position: 1
title: 蒸馏路线综述
description: 从教师概率分布蒸馏的四份配方——GLiDE（论文级架构与公式）、kudhab（从 Karpo 两阶段 KL 蒸馏）、Perplexity Decider（27B 全参微调 + flash 蒸馏）、JEV-9B（单卡 B200 约 3 小时），数据效率最高的路线
keywords: [蒸馏, 知识蒸馏, KL, RPS, GLiDE, kudhab, Perplexity Decider, JEV-9B, AutoTrust]
---

# 蒸馏路线综述

教师不给标签，给**完整概率分布**——学生用 KL/RPS 去贴教师的分布。数据效率是四条训练路线里最高的，前提是有一个值得学的教师：

| 方案 | 教师 | 学生 / 成本 | 亮点 |
| --- | --- | --- | --- |
| [GLiDE](./glide.md) | 推理教师池（多教师池化） | 论文（arXiv 2611.26509） | 混合骨干双向化 + 255 路读出头的完整架构与公式；0.3×CE + 0.7×KL 损失；免参数循环深度 |
| [kudhab](./kudhab.md) | Karpo Decision 31B（0.4.1 榜单 =2） | 31B，Decision Index 73.04（并列 =2） | Gemma 4 31B + 冻结选项码读出；两阶段 KL 蒸馏 + 4 学生权重平均；Apache-2.0 |
| [Perplexity Decider](./perplexity-decider.md) | 主模型 27B 全参微调（flash 版从 27B 蒸馏） | v1.3 27B（gated） | Qwen3.8-27B 全参微调 + 255 行 readout、非因果 full-attention；训练细节未完整公开；0.4.1 榜单 =7 |
| [JEV-9B（AutoTrust）](./autotrust-decider-mini-9b.md) | Jev 1.13 官方输出分布 | 9B，40.2M 可训练参数（0.5%） | **单张 B200 约 3 小时**；KL + RPS 损失；Apache-2.0 |

**选这条路的两种起手**：官方 Jev 的 API 输出就是现成教师（JEV-9B 路数，几乎零成本起步）；开源榜单头部模型的输出分布也可以当教师（kudhab 路数，学生从 Karpo 蒸馏后同样进入 =2 组，是"青出于蓝"的案例）。
