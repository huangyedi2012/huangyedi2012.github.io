---
slug: /open-source/sieve-31b-v4
sidebar_position: 2
title: Sieve-31B-v4
description: Sthānika AI 的 Sieve：全量微调 CE + 0.3×Brier、10 层双向注意力、双种子 0.35/0.35/0.30 权重混合、22 类温度校准，Apache-2.0
keywords: [Sieve, Sthanika, Gemma 4 31B, Brier, 双向注意力, 权重混合, 温度缩放, 决策模型]
---

# Sieve-31B-v4

> **开发方 · Sthānika AI**：印度海得拉巴的独立研究实验室（2026 年 6 月成立），是二十年历史的数字创新公司 PurpleTalk 的研究部门，由联合创始人 Sridhar Muppidi 领导。"Sthānika" 梵语意为"本地的"——信条是小而专、可自托管的开源模型；Sieve 已在 PurpleTalk 的产品 Ello 与 Mina 中落地。

Sthānika AI 的 31B 决策模型（sieve.one），基座 gemma-4-31B-it。训练细节公开得非常完整（损失系数、混合权重、GPU 时数俱全）。权重 **Apache-2.0**。

| 项目 | 内容 |
| --- | --- |
| 基座 | google/gemma-4-31B-it |
| 数据 | Stage 1：1,012,882 条记录（1,307,608 题）；Stage 2：96,000 条混合集（14.5% 新数据 + replay） |
| 损失 | 选项标签 logits 上的 CE + 0.3 × multi-class Brier |
| 校准 | 全局 T=1.167 + 22 个 per-category 温度（按"题型×选项数×state 种类"） |
| 结果 | DI 0.3 public suite **72.01**；校准 split ECE **0.008** |
| 榜单 | Decision Index 0.4.1 **=3** · Full 71.52 / Public 72.01 |

## 两阶段训练

- **Stage 1 全量微调**：60 层 decoder 的全部 linear projections（29.3B 参数），embedding/norm 冻结；10 个 global attention 层**双向化**（50 个 sliding-window 层保持因果）；AdamW lr 2e-6，1 epoch，7,914 步；两个种子各 8×A100 约 108 小时（合计约 1,735 GPU-hours）；
- **最终权重 = 0.35×seed0 + 0.35×seed1 + 0.30×backbone**，从 21 个候选中按内部测试集选出（Decision Index 基准未参与选择）；
- **Stage 2 定向改进**：rank-32 LoRA，96,000 条混合集（新数据含钓鱼邮件、stance、BANKING77 intents、群组排序、和弦质量），其中 1,600 条 replay 带 0.2 权重的蒸馏项；发布权重 = stage-1 + 0.75 × (stage-2 − stage-1)。

## 数据增强

选项置换、"none of the above" 增强（作为正确答案/错误选项/最小对）、无关干扰项。公开数据集**绝不用其 test/validation split**，训练文件以 SHA-256 清单记录。

## 校准

温度缩放到类目级别：`head.pt` 存全局 T=1.167 + 22 个 per-question-category 温度（0.850–1.333），类别由 类型 × 选项数（2 / 3-4 / 5-9 / 10-25 / 26+）× state 种类 决定，按 NLL 在校准 split（15,972 题）双序读取下拟合。校准 split 上 ECE **0.008**。

## 结果

- DI 0.3 public suite **72.01**（v3 为 71.68），140,178 个请求全答完（覆盖率 100%）；
- 分项（chance-corrected）：Tools & Automation 87.2 / Retrieval & Classification 75.9 / Language 71.8 / Knowledge & Reasoning 62.6 / Arts & Human Taste 61.6。

## 原文

- [Sieve-31B-v4 模型卡](https://huggingface.co/sthanika-ai/Sieve-31B-v4)
