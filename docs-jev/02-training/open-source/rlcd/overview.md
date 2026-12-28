---
sidebar_position: 1
title: RLCD 与强化学习路线综述
description: 天花板最高的路线——Karpo（RSI+Model Fusion+RLCD，发布时自报第 1，0.4.1 榜单 =2 / Full 73.86）、RSI-Jev（75 天 10 版）、Clef（Cloudflare）、StartLux（RLCD² + AutoThink）、Laya（2×T4 就能训）；奖励函数以恰当评分规则为主
keywords: [RLCD, 强化学习, Karpo, RSI-Jev, Clef, StartLux, Laya, 恰当评分规则, REINFORCE, GRPO]
---

# RLCD 与强化学习路线综述

这一路线多数把恰当评分规则（Brier 等）当 RL 的奖励函数，直接对"校准得好不好"做优化——天花板最高，工程要求也最高：

| 方案 | 方法 | 亮点 |
| --- | --- | --- |
| [Karpo Decision 31B](./karpo-decision-31b.md) | RSI 多轮自我改进 + Model Fusion + RLCD | **Decision Index 0.4.1 Full 73.86（=2）**；发布时自报 73.9 排第 1；Top-1 ECE 0.023 |
| [RSI-Jev](./rsi-jev.md) | SFT + RL（NDCG rerank）+ 权重平均 + early-exit | 自动化循环 75 天发布 10 版、912 个实验全记录；MIT/Apache-2.0 |
| [Clef 与 Clef-flash](./clef.md) | 冻结 Qwen3.8-27B/3.5-9B + routing head + LoRA r256；标签平滑 CE + Brier，RLCD 作次级目标 | 带视觉、64k 上下文；Apache-2.0 |
| [StartLux-Decision v1.1](./startlux-decision.md) | 三阶段 SFT + **RLCD²**（GRPO 式，proper scoring rule 奖励 + 冻结打分器）；Instant 双向单遍 / AutoThink 门控思考 | 论文公式级公开；0.8B–27B；权重 CC BY-NC 4.0（代码 Apache-2.0）；0.4.1 榜单 27B Instant =7 |
| [Laya](./laya.md) | 对加噪 logits 做 REINFORCE，奖励 = 恰当评分规则 | ModernBERT 级实现，**2×T4 就能训**，最便宜的 RL 入门 |

这一路的"信号"多来自评分规则本身——**不需要人类偏好对，奖励可以自动算**，这正是它比 RLHF 简单的原因。具体做法并不完全一致：Laya/Karpo 以恰当评分规则为奖励，RSI-Jev 用 NDCG@5 重排奖励 + KL 锚定，Clef 以 CE+Brier 为主、RLCD 作次级目标。门槛主要在评测门控与训练稳定性：想入门先读 Laya（消费级显卡起步），想冲榜再学 Karpo 的 RSI 纪律（方法细节见[自我改进循环](/jev/open-source/rsi-loops)）。
