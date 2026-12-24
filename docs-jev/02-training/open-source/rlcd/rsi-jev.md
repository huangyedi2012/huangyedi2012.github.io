---
slug: /open-source/rsi-jev
sidebar_position: 2
title: RSI-Jev
description: Shanghua Gao 的 RSI-Jev：自动化研究循环 75 天发布 10 个版本、912 个实验全记录；SFT+RL（NDCG rerank）+ 权重平均 + early-exit，MIT/Apache-2.0
keywords: [RSI-Jev, recursive self-improvement, NDCG reranking, early-exit, 权重平均, 自动化研究, AutoScientists]
---

# RSI-Jev

> **开发方 · Shanghua Gao**：哈佛大学博士后研究员（Marinka Zitnik 实验室，医学院生物医学信息学系），南开大学博士；代表作包括 Res2Net、TxAgent、ToolUniverse 与 NeurIPS 2026 的 AutoScientists。RSI-Jev 是他把"自我改进 agent 团队"的方法搬到决策模型训练上的产物。

Shanghua Gao 的**递归自我改进研究循环**（AutoScientists 的下一代）：75 天发布 10 个 release（v1.0 → v7.1-VL），**912 个实验全部记录（含失败）**。代码 MIT、权重 Apache-2.0，全部 14 个版本公开。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.5 系列（0.8B–4B）→ v6.1-VL-27B 用 Qwen3.8-27B |
| 数据 | 数据循环 round 7–33，来源数 977 → 1,747；v7.0-VL 一次性训练 2.76M examples |
| 方法 | SFT + RL（listwise NDCG@5 reranking reward + KL anchor）+ 权重平均 + early-exit heads |
| 校准 | 每 exit 一个温度 + exit policy；权重平均后必须重拟合温度 |
| 结果 | v6.1-VL-27B DI 0.3 **65.64**（对比图上超 Perplexity Decider v1.1、Clef 与 Jev 57.96） |
| 榜单 | v6.1-VL-27B（auto）**=16** · Full 58.60 / Public 65.64；v7.0-VL-4B =24 · Full 49.93 |

## 版本演进中的关键发现

每一版都在解决上一版的具体问题，这条线索本身就是教材：

- **v1.0**：benchmark train split 可 +0.12 但损害通用知识 → 加 **15% general replay** 后保住；per-question confidence head（禁止 sharpen score 题）→ ECE 0.074；
- **v2.0**：冻结塔下训 1/3 会破坏决策 benchmark → **底部 8 层用 1/10 学习率**修复；
- **v3.0**：首次 RL 有效——**listwise reranking reward（16 候选上的 NDCG@5）+ KL anchor**：hippo R@1 +60%；"confident mistake 记 4× timid correct"的惩罚把校准前 ECE 0.200→0.082；
- **v4.0-VL**：读图；"unknown" 数据使 ambiguous 场景 0.679→0.891；发现 readout bug（按各自 token 而非分隔符 pool）后 CLINC150 0.383→0.753；
- **v5.0-VL**：early-exit heads 读 detached 层副本；**10,000 步干净语料胜过 40,000 步旧语料**；
- **v6.1-VL**：两个 LoRA 按 0.5/0.5 **权重平均**超过成员；平均会收缩 logits 导致欠自信——**需重拟合温度**；
- **v7.0-VL**：**option echo（重复读选项列表）+ prefix-bidirectional attention + option-order consistency loss**，4B pick set +3.5/+2.6/+3.8；
- **v7.1-VL**：early-exit heads 加 QK-norm + bounded temperature（修复数值溢出；QK-Norm 与 softcap 的机制对照见 [Gemma 4 31B](/models/gemma-4-31b)）；DI 0.3：4B 60.61→**63.04**。

## 分级推理（effort）

`effort` 参数控制读到第几层：`low`（16 层，中位 24 ms）、`medium`（20 层）、`high`（32 层）、`auto`（首个足够自信的层退出，27B 对应 48/56/64 层）。

循环的谱系、适用条件与已知边界，见开源复现实践末尾的[自我改进循环与研究自动化](../rsi-loops.md)。

## 原文

- [RSI-Jev 仓库](https://github.com/Shanghua-Gao/RSI-Jev)
