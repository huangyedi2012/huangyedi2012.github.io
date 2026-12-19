---
slug: /open-source/glide
sidebar_position: 1
title: GLiDE：从推理教师蒸馏决策模型
description: Fastino Labs 的论文 GLiDE（arXiv 2611.26509）：双向化 + 255-way readout，4 阶段渐进蒸馏，损失 0.3×CE + 0.7×KL，Decision Index 73.37、ECE 2.1%
keywords: [GLiDE, 蒸馏, reasoning teacher, KL 散度, log-linear pooling, Qwen3.8, 双向注意力, 决策模型]
---

# GLiDE：从推理教师蒸馏决策模型

Fastino Labs 的论文（arXiv [2611.26509](https://arxiv.org/html/2611.26509v1)，2026-11-19，CC BY 4.0）：**GLiDE: A Fast, Calibrated Decision Model Distilled from Reasoning Teachers**。家族覆盖 0.4B–27B。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.8-27B（hybrid：16 full-attention 层 + 48 Gated DeltaNet 层） |
| 方法 | 4 阶段渐进训练 + 多教师蒸馏 |
| 损失 | $0.3 \times$ gold CE $+\ 0.7 \times$ KL(teacher‖student) |
| 校准 | **不做事后温度拟合**——校准直接来自训练目标 |
| 结果 | DI 0.4.1 Full **73.37**；ECE **2.1%**；median 92.9 ms（27B V1.2 为 71.52 / ECE 2.0%） |
| 榜单 | Decision Index 0.4.1 **#5** · Full 73.37 / Public 72.49 |

## 架构改造

- 移除 16 个 full-attention 层的 causal mask（**双向化**），Gated DeltaNet 层保持因果；
- **255-way readout**：255 个单 token 选项码；
- 训练时打乱选项顺序，同一 permutation 同步应用于目标分布。

## 训练数据

- 全流程 **>1.6M distinct questions、>500 task families、约 2.3B training tokens、267 screened domains**；
- 最终阶段 **374,720 条**（377,942 条去重后移除 3,222 条）；
- 小模型蒸馏用 3.4M questions 语料（标签生成 22 GPU 上 4.5 小时）。

## 四阶段渐进训练

1. **Stage 1 推理教师**：LoRA（rank 64）两步——先用约 6,400 条"推理后答对"的样本训练；再让模型对约 135K 问题思考，收集 post-thinking 概率分布，第二个 LoRA 轮直接预测分布；
2. **Stage 2 单次前向转换**：去 causal mask + 加 readout，多教师软目标蒸馏；
3. **Stage 3 五个短轮**：每轮新旧权重平均 $\theta_{3,r} = \tfrac{1}{2}(\theta_{3,r-1} + \tilde\theta_{3,r})$；
4. **Stage 4 最终 post-training**：多教师路由软目标；V1.2 = 两个 seed 权重平均。

## 损失与目标分布

$$
\mathcal{L}(\theta) = -\alpha \log p_\theta(y \mid x) + (1-\alpha)\, D_{KL}\!\left(q \,\|\, p_\theta\right), \qquad \alpha = 0.3
$$

- 教师置信度 $\kappa(x) = \max_k q_{\text{direct}}(k \mid x)$，阈值 $\eta = 0.8$：$\kappa \ge \eta$ 用教师直答分布，否则 $q = \tfrac{1}{2}(q_{\text{think}} + q_{\text{direct}})$；
- **Multi-Teacher**：按任务做 log-linear pooling，权重 $\lambda_{f,t} \in [0,4]$ 在 5% held-out 上拟合；教师共识出错时替换为 gold-anchored 目标；
- 知识题把 "I don't know" 当普通选项，弃权目标来自学生自身置信度。

超参：最终阶段全参微调，AdamW，lr 1e-6，batch 128，2,928 步（1 epoch）；每个 seed 约 6 小时 × 8 张 B200。**训练后不拟合温度**。

## 结果

- DI 0.4.1：GLiDE V1.2（27B）**71.52**（225 模型第 1）；**GLiDE**（凸组合版，recurrent depth）**73.37**，ECE 2.1%，latency 122 ms；
- 校准：mean confidence 82.6% vs accuracy 81.5%；conf≥0.9 保留 56.0% 答案、其中 97.4% 正确；**Brier 0.257**；
- 消融（125K 样本）：causal+gold 60.42 → 双向+gold 61.78 → 双向+软目标 62.59——**双向化和软目标蒸馏各有贡献**；
- 小模型蒸馏增益：0.8B +2.4 点、2B +1.1 点。

## 原文

- [GLiDE (arXiv 2611.26509)](https://arxiv.org/html/2611.26509v1)
