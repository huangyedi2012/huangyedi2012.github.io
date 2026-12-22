---
sidebar_position: 1
title: RLCD 与强化学习路线综述
description: 天花板最高的路线——Karpo（RSI+Model Fusion+RLCD，Decision Index 73.9 榜一）、RSI-Jev（75 天 10 版）、Clef（Cloudflare）、Laya（2×T4 就能训），奖励函数都是恰当评分规则
keywords: [RLCD, 强化学习, Karpo, RSI-Jev, Clef, Laya, 恰当评分规则, REINFORCE]
---

# RLCD 与强化学习路线综述

把恰当评分规则（Brier 等）当 RL 的奖励函数，直接对"校准得好不好"做优化——天花板最高，工程要求也最高：

| 方案 | 方法 | 亮点 |
| --- | --- | --- |
| [Karpo Decision 31B](./karpo-decision-31b.md) | RSI 多轮自我改进 + Model Fusion + RLCD | **Decision Index 73.9 全场第一**，Top-1 ECE 0.023 |
| [RSI-Jev](./rsi-jev.md) | SFT + RL（NDCG rerank）+ 权重平均 + early-exit | 自动化循环 75 天发布 10 版、912 个实验全记录；MIT/Apache-2.0 |
| [Clef 与 Clef-flash](./clef.md) | 冻结 Qwen3.8-27B/3.5-9B + routing head + LoRA r256；标签平滑 CE + Brier，RLCD 作次级目标 | 带视觉、64k 上下文；Apache-2.0 |
| [Laya](./laya.md) | 对加噪 logits 做 REINFORCE，奖励 = 恰当评分规则 | ModernBERT 级实现，**2×T4 就能训**，最便宜的 RL 入门 |

共同点是 RLCD 的"信号"来自评分规则本身——**不需要人类偏好对，奖励可以自动算**，这正是它比 RLHF 简单的原因。门槛主要在评测门控与训练稳定性：想入门先读 Laya（消费级显卡起步），想冲榜再学 Karpo 的 RSI 纪律（方法细节见[自我改进循环](/jev/training/rsi-loops)）。
