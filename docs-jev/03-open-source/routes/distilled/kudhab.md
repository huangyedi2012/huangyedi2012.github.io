---
slug: /open-source/kudhab
sidebar_position: 2
title: kudhab
description: plantwaterer 的 kudhab（31B）：从 Karpo Decision 输出做两阶段 KL 蒸馏 + 权重平均，Apache-2.0，Decision Index 73.04（rank 3），配方与数据许可全部公开
keywords: [kudhab, KL 蒸馏, 权重平均, model soup, Gemma 4 31B, Karpo Decision, Apache-2.0]
---

# kudhab

> **开发方 · plantwaterer（独立开发者）**：Hugging Face 社区用户，非公司出品；以罕见的复现纪律著称——训练配方、全部超参、逐数据源的许可清单都随模型一并公开。

Hugging Face 用户 plantwaterer 的 31B 决策模型（𒋻𒇥），起点是两个 Gemma-4-31B-it 微调的均匀平均，再从 **Karpo Decision 31B 的输出分布**做两阶段蒸馏。训练配方、超参、数据许可全部公开，**Apache-2.0**。

| 项目 | 内容 |
| --- | --- |
| 基座 | munku + Jeffan-31b-1710 的 0.5/0.5 均匀平均（均为 gemma-4-31B-it 微调） |
| 方法 | 两阶段 KL 蒸馏 + 4 学生权重平均 |
| 校准 | readout 冻结、softmax 温度 1（校准来自蒸馏目标本身） |
| 结果 | DI 0.4.1 Full **73.04**（rank 3）；自测 public suite 73.96；延迟 291–324ms → **92–93ms** |
| 榜单 | Decision Index 0.4.1 **=2** · Full 73.04 / Public 73.96 |

## 训练数据

- 4 个学生共用 **420,731 questions** = munku 的 384,663（去除 130 合成行）+ 新增 36,198（VAST、ACOS、When2Call、SuperGPQA、RAGTruth、Habermas Machine 等，逐一标注许可）；
- Stage 2 新增 34,856 题：MultiRC（select-all）11,217、GSM8K 10,000（干扰项取其他题答案）、BANKING77 8,638、GoEmotions 5,001；
- 教师软目标来自 Karpo Decision 31B；另有 MiMo-V2.6-Pro-RL 5,354 题。

## 两阶段蒸馏

- **Stage 1**：4 个学生并行（自研 trainer + karpo-decision 的模块）——3 个 seed 在 359,747 条有教师目标的题上，**loss = 仅 KL 散度**（无 gold）；1 个 seed 在全部 420,731 条上，loss = $0.8 \times$ KL $+ 0.2 \times$ gold CE；随后 4 学生 0.25 each 均匀平均；
- **Stage 2（最终模型）**：从平均值出发再训 2,152 步 / 137,708 题，loss = 仅 KL；lr 5e-7（Stage 1 为 1e-6），100 warm-up + cosine decay；AdamW (0.9, 0.95)，64 questions/step，bf16 compute over fp32 master weights，grad clip 1.0；
- 只训练 60 层 decoder 的 linear projections（29.3B 参数），embeddings/norms/readout 冻结；readout 由 embedding 构建（**未训练**），softcap $30\tanh(x/30)$。

## 结果

- DI 0.4.1（345 模型）：Full **73.04**（rank 3）；same-skill 69.53、new-domain 61.57；
- 相比起点 merge：public 71.10 → 73.96；延迟 291–324ms → 92–93ms；
- 分阶段增益：起点 72.18 → 单学生 73.38 → 4 学生平均 73.62 → Stage 2 **+0.34 → 73.96**；
- 与教师（karpo-decision-31B）分数相关性 0.96（public）/ 0.98（private）。

## 原文

- [kudhab 模型卡](https://huggingface.co/plantwaterer/kudhab)——含完整超参与数据许可清单
