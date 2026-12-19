---
slug: /open-source/karpo-decision-31b
sidebar_position: 1
title: Karpo Decision 31B
description: RSI 多轮自我改进 + Model Fusion + RLCD：Karpo 31B 的完整训练配方，Decision Index 0.4.1 全场第一（73.9），Top-1 ECE 0.023
keywords: [Karpo Decision 31B, RSI, recursive self-improvement, Model Fusion, model soup, RLCD, Gemma 4, 决策模型训练]
---

# Karpo Decision 31B

Karpo Research（MachinePulse）于 2026-11-13 发布的多模态决策模型，基座 **Gemma 4 31B**，另有 0.8B–12B 共 6 个尺寸开源。是训练细节公开得最丰富的社区方案之一。

| 项目 | 内容 |
| --- | --- |
| 基座 | Gemma 4 31B |
| 方法 | RSI 多轮循环 + Model Fusion + RLCD |
| 校准 | RLCD + 按题型温度（held-out 拟合） |
| 结果 | Decision Index 0.4.1 Full **73.9**（300 模型第 1）；Top-1 ECE **0.023**；JevBench Calibration 94.1 |
| 榜单 | Decision Index 0.4.1 **=2**（与 GLiDE、kudhab 并列）· Full 73.86 / Public 75.05 |

## 训练方法：RSI 循环

**RSI（recursive self-improvement）** 多轮循环，每轮三步：

1. **训练候选**：full fine-tuning 与 LoRA 两种 regime 各训若干候选；
2. **打分**：public suite 与自建 unseen-domain 评测集按 **6:4** 加权——unseen-domain 集（10 categories、283 subcategories）**只用于打分、不用于训练**，防止过拟合到评测；
3. **Model Fusion**：把 5 个 checkpoint 做 uniform average（model soup）——3 个来自全参微调、2 个来自 LoRA（LoRA 权重先 fold 再平均）。**只在加权分胜过当前模型时才替换**，融合后不再继续训练。

纪律细节：接受规则先于运行固定；每臂 2 个随机 seed，差异落在 seed 噪声内视为平局（同 recipe 不同 seed 差 1.4 点：72.05% vs 70.62%）；TIES/DARE/layer-wise scaling/进化搜索 merge 都试过，均不超过 uniform average。

## RLCD 与损失

- **RLCD**（Reinforcement Learning for Calibrated Decisions）：reward 是对完整概率分布的 **strictly proper scoring rule**；标签有分歧时保留分布、不让它塌缩成 one-hot。
- **校准**：RLCD 之外，在 held-out 集上按题型拟合温度（per-question-type temperature）；未做 base-rate 校正（提及 EM prior correction 为可选项）。

## 架构与工程

- 读出头从 LM head 的 255 个单 token 选项码行初始化，softmax 带 per-type 温度；
- **branch attention**：shared block + 每个问题一个 branch（position ids 重启）；10 个 global 双向层 + 50 个 sliding-window 1,024-token 因果层；
- 训练时**随机打乱选项顺序**；
- FP8 + CUDA graphs、Triton global attention：30k-token 分支 fwd+bwd 从 14.7ms 降到 8.5ms。

## 结果

- Decision Index 0.3 public（37 benchmarks）**75.0**（官方 kit）；
- JevBench Capability **87.2**（243 个 Jev-class 开源模型第 3）；四轴 Intelligence 80.2 / **Calibration 94.1** / Speed 88.3 / Cost 57.9；
- Top-1 ECE **0.023**；中位延迟 95 ms / p80 245 ms（RTX PRO 6000，全部 140,217 请求）；
- unseen-domain 全集均值 65.5%（Jev 1.14 为 60.8%），10 类全部领先；fusion 相对最佳单 checkpoint 在 unseen 上 **+1.6 点**。

## 原文

- [Karpo Decision 31B](https://karpo.ai/blog/karpo-decision-31b)
- 权重：MachinePulseAI/karpo-decision-31B（发布时 MachinePulse Community License，2026-11-16 起转 **Apache-2.0**）；代码 github.com/machinepulse-ai/karpo-decision
