---
sidebar_position: 0
slug: /
title: LLM 训练
description: 预训练、微调（SFT）与对齐（RLHF / DPO）等训练技术
---

# LLM 训练

本主题介绍大语言模型的训练技术：

- **预训练**：数据流水线与分布式训练
- **微调与对齐**：SFT、RLHF、DPO、GRPO 与参数高效微调
- **损失函数**：交叉熵、标签平滑、Brier、Focal、Ranked Probability Score、KL 辅助损失与温度校准

## 损失函数专题

- [交叉熵与 KL 散度](./loss-functions/cross-entropy.md)：分类损失的地基，理解 softmax、软目标与温度
- [标签平滑](./loss-functions/label-smoothing.md)：把 one-hot 目标向均匀分布混合，抑制过度自信
- [Brier 分数](./loss-functions/brier-score.md)：概率预测的平方误差，作为校准型辅助损失
- [Focal Loss](./loss-functions/focal-loss.md)：按样本难度给交叉熵加权
- [Ranked Probability Score](./loss-functions/ranked-probability-score.md)：给有序类别设计的累积分布平方误差
- [KL 辅助损失](./loss-functions/auxiliary-kl.md)：锚定冻结基座分布、约束选项顺序一致性
- [温度缩放与 ECE](./loss-functions/calibration.md)：训练后校准与可靠性评估

> 🚧 内容持续更新中，欢迎在 GitHub 上提 Issue 交流。
