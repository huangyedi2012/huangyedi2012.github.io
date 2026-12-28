---
sidebar_position: 1
title: 校准项与混合目标路线综述
description: CE 为主、校准项为辅的四份配方——FlexDM（纯推理 + 自蒸馏 CE+KL+Brier）、Sieve-31B-v4（全参 CE+0.3×Brier）、Lev（CE+Brier+ordinal 三项损失，ECE 0.43→0.08）、OmniJev（FiLM 头 + CORAL/CORN 序数头）
keywords: [校准, 混合损失, Brier, ordinal, FlexDM, Sieve-31B-v4, Lev, OmniJev, CORAL]
---

# 校准项与混合目标路线综述

监督路线只管准确；这一路线在 CE 之外**显式加入校准型辅助项**（Brier、ordinal、KL），让"答得对"和"概率准"同时进目标函数：

| 方案 | 损失配方 | 亮点 |
| --- | --- | --- |
| [FlexDM 与 FlexDM-LoRA](./flexdm.md) | CE + 1.0×KL + 0.3×Brier（自蒸馏） | 不改权重的 question-first 读法与 ≤3,000 token 两遍读取；LoRA 只训 7 个投影；按选项数拟合温度公式 |
| [Sieve-31B-v4](./sieve-31b-v4.md) | 全参 CE + 0.3×Brier 两阶段（双 seed 混合 + rank-32 LoRA 0.75 合并） | 10 层 global 双向 + 50 层滑窗因果的双向化改造；全局 + 22 类温度校准；Apache-2.0 |
| [Lev](./lev.md) | CE + Brier + ordinal 三项损失 | 200k 真实公开数据样本；按"题型 × 读出模式 × 选项数区间"分桶拟合温度，**ECE 0.43 → 0.08** |
| [OmniJev](./omnijev.md) | "概率评分规则"（ms-swift：无平滑 CE + score 题 RPS）+ CORAL/CORN 序数头 | `Qwen3.5-{0.8,2,4}B` + LoRA r32 的多模态小模型；前缀分支缓存隔离线性注意力泄漏；Jev 兼容接口加 abstain/region 扩展；Apache-2.0，未上榜 |

**何时选这条路线**：纯 CE + 温度的基线建完之后，如果 ECE 还压不下去，把 Brier 加进目标函数通常是最便宜的下一步。注意三个方案的辅助项权重都是 0.3 量级——**校准项是调味料，不是主菜**。
