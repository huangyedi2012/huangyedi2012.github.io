---
sidebar_position: 0
slug: /
title: LLM 训练
description: 预训练、梯度与优化器、分布式训练、微调与对齐、损失函数等训练技术
---

# LLM 训练

本主题介绍大语言模型的训练技术：

- **预训练**：[数据流水线与训练配方](./pretraining.md)（规模化见下文分布式训练专题）
- **梯度与优化器**：[反向传播与梯度](./gradient-optimizer/backpropagation.md)、[优化器](./gradient-optimizer/optimizers.md)、[学习率调度与 warmup](./gradient-optimizer/lr-schedule.md)——训练循环的地基
- **分布式训练**：[分布式训练综述](./distributed-training/overview.md)——显存与算力两笔账、DP / TP / PP / SP·CP / EP 与工程实践
- **微调与对齐**：SFT、RLHF、DPO、GRPO 与参数高效微调
- **训练框架**：[训练框架综述](./training-frameworks/overview.md)——ms-swift 上手，Megatron-LM / DeepSpeed / verl 选型（🚧 持续补充）
- **损失函数**：交叉熵、标签平滑、Brier、Focal、Ranked Probability Score、KL 辅助损失与温度校准

## 梯度与优化器专题

- [梯度与优化器综述](./gradient-optimizer/overview.md)：前向算损失 → 反向算梯度 → 优化器更新参数，三步一张地图
- [反向传播与梯度](./gradient-optimizer/backpropagation.md)：计算图与链式法则的数字示例、一次反向拿全部梯度、6ND 里反向为什么占 4ND、梯度消失/爆炸
- [优化器](./gradient-optimizer/optimizers.md)：SGD → 动量 → Adam/AdamW 的进化主线、12 字节/参的显存账、LLM 超参速查
- [学习率调度与 warmup](./gradient-optimizer/lr-schedule.md)：warmup 在躲什么、cosine / linear / inverse-sqrt / WSD 的取舍、峰值 lr 随模型与 batch 怎么调

## 分布式训练专题

- [分布式训练综述](./distributed-training/overview.md)：先算清显存（16 字节/参数）与算力（6ND）两笔账，一张图看全 DP / TP / PP / SP·CP / EP
- [集合通信操作](./distributed-training/collectives.md)：AllReduce / ReduceScatter / AllGather / AllToAll 的语义、环状实现、通信量公式与重叠技巧
- [数据并行与 ZeRO/FSDP](./distributed-training/data-parallel.md)：DDP 梯度同步 → ZeRO-1/2/3 每卡省多少（7B：112 GB → 14 GB）→ FSDP
- [PyTorch FSDP 与 FSDP2](./distributed-training/fsdp.md)：FSDP1 的 FlatParameter / wrap 单元 vs FSDP2 的 fully_shard + DTensor，混合精度、预取与 HSDP
- [张量并行](./distributed-training/tensor-parallel.md)：Megatron 列并行/行并行、每层通信账、序列并行 SP 与上下文并行 CP
- [流水线并行](./distributed-training/pipeline-parallel.md)：GPipe / 1F1B / interleaved 1F1B、气泡公式、micro-batch 怎么选
- [混合并行与工程实践](./distributed-training/practice.md)：3D/4D 组装范例、MoE 专家并行、激活重计算、MFU 与框架选型

## 微调与对齐专题

- [后训练综述](./fine-tuning/overview.md)：基座 ≠ 助手——SFT / RLHF / DPO / GRPO / RLVR 一张流程图一条主线
- [SFT：监督微调](./fine-tuning/sft.md)：chat template 与 loss mask、数据质量 > 数量（LIMA 的 1,000 条）、灾难性遗忘
- [RLHF 与 PPO](./fine-tuning/rlhf.md)：Bradley-Terry 奖励模型、KL 惩罚、四个模型的显存代价、reward hacking
- [DPO 及变体](./fine-tuning/dpo.md)：两步推导、β 的作用、IPO/KTO/ORPO/SimPO
- [GRPO 与可验证奖励](./fine-tuning/grpo.md)：组内相对优势替掉价值模型、RLVR、DeepSeek-R1 的启示
- [参数高效微调](./fine-tuning/peft.md)：LoRA 低秩假设与超参、QLoRA 4-bit NF4、LoRA vs 全参

## 训练框架专题

- [训练框架综述](./training-frameworks/overview.md)：一张分层地图——并行引擎 / 全流程框架 / RL 框架 / 组件库各管哪一层，以及怎么选
- [ms-swift：把微调流水线装进一条命令](./training-frameworks/ms-swift.md)：魔搭官方的一站式微调 / 对齐 / 部署框架——五分钟 LoRA 上手、命令速查、v4 与 v5 的关系
- Megatron-LM、DeepSpeed、verl：🚧 计划中

## 损失函数专题

- [交叉熵与 KL 散度](./loss-functions/cross-entropy.md)：分类损失的地基，理解 softmax、软目标与温度
- [标签平滑](./loss-functions/label-smoothing.md)：把 one-hot 目标向均匀分布混合，抑制过度自信
- [Brier 分数](./loss-functions/brier-score.md)：概率预测的平方误差，作为校准型辅助损失
- [Focal Loss](./loss-functions/focal-loss.md)：按样本难度给交叉熵加权
- [Ranked Probability Score](./loss-functions/ranked-probability-score.md)：给有序类别设计的累积分布平方误差
- [KL 辅助损失](./loss-functions/auxiliary-kl.md)：锚定冻结基座分布、约束选项顺序一致性
- [温度缩放与 ECE](./loss-functions/calibration.md)：训练后校准与可靠性评估

> 🚧 内容持续更新中，欢迎在 GitHub 上提 Issue 交流。
