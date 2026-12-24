---
sidebar_position: 6
title: 参数高效微调：LoRA 与 QLoRA
description: LoRA 的低秩假设与公式、rank/alpha/目标模块怎么选、QLoRA 的 4-bit NF4 + 双重量化 + paged optimizer、LoRA 与全参微调的取舍与选型
keywords: [LoRA, QLoRA, PEFT, 参数高效微调, 低秩适配, NF4, 4-bit 量化, rank, alpha, 全参微调]
---

# 参数高效微调：LoRA 与 QLoRA

:::note[前置]
[SFT](./sft.md)——LoRA 通常就是 SFT（或 DPO）的省钱形态；显存背景见[分布式训练综述](../distributed-training/overview.md)。
:::

全参微调 70B 要 8×H100 起步（显存账本：16 字节/参数），而大多数微调任务——改风格、加格式、小域适配——并不需要更新全部知识。**PEFT**（Parameter-Efficient Fine-Tuning）冻结基座，只训练一小撮新增参数。事实上的标准是 **LoRA**。

## LoRA：权重更新是低秩的

假设：微调带来的权重变化 $\Delta W$ 是**低秩**的——用不着全矩阵的自由度。把它分解成两个小矩阵的乘积：

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A, \qquad A \in \mathbb{R}^{r \times k},\ B \in \mathbb{R}^{d \times r},\ r \ll \min(d, k)
$$

- **初始化**：$A$ 高斯随机、$B = 0$ → 训练开始时 $\Delta W = 0$，模型行为与基座完全一致；
- $\alpha / r$ 是缩放系数：调增量强度的"音量旋钮"（常用 $\alpha = r$ 或 $2r$；调强度时通常动 α 而不是动 rank）；
- **推理可合并**：$W' = W_0 + \frac{\alpha}{r} BA$ 直接加进权重，**零额外延迟**；也可以不合并、按任务热插拔适配器；
- **挂载位置**：q/k/v/o 投影 + FFN 三个矩阵（"all linear" 是当前默认建议，只挂 q/v 是旧习惯）；
- **参数量**：7B 模型全部线性层挂 LoRA，r=8 约 20M（≈ 0.3%），r=64 约 2%。

| 超参 | 常用值 | 说明 |
| --- | --- | --- |
| r（rank） | 8 ~ 64 | 任务越"偏门"/数据越多越大；翻 r ≈ 翻容量 |
| α | r 或 2r | 有效缩放 α/r = 1.0 或 2.0 |
| LoRA dropout | 0 ~ 0.1 | 数据少时防过拟合 |
| 目标模块 | all linear | attention + FFN 的所有线性层 |

## QLoRA：单卡微调 65B

QLoRA（Dettmers et al., 2023）把"冻结的基座"压到 **4-bit** 存储，LoRA 增量仍保持 BF16 高精度：

- **NF4**（4-bit NormalFloat）：针对正态分布权重的信息论最优 4-bit 编码；
- **双重量化**：连量化常数本身也再量化一次，再省约 0.4 bit/参数；
- **paged optimizer**：优化器状态走分页内存，长序列的显存尖峰不会崩；
- 反向时把 4-bit 权重按需反量化成 BF16 参与计算——**计算仍是 BF16，只是存储是 4-bit**。

成果：65B 模型在**单张 48 GB** 卡上完成微调。代价：反量化带来训练降速，4-bit 量化有轻微质量损失（QLoRA 论文验证 LoRA 增量能补回来）。

## LoRA 还是全参？

| | 全参微调 | LoRA / QLoRA |
| --- | --- | --- |
| 显存 | 高（模型状态 16 字节/参，其中优化器 12 字节；见[显存账本](../distributed-training/overview.md)） | 基座 2 字节/参（QLoRA 0.5）+ 增量 |
| 效果 | 大数据 / 大域移位的上限 | 小数据、风格与格式任务上接近全参 |
| 灾难性遗忘 | 幅度大 | 天然受限（基座冻结） |
| 多任务 | 每个任务一份完整模型 | 一个基座 + 多个几百 MB 适配器 |
| 部署 | 每任务独立权重 | 合并进权重，或运行时热插拔 |

经验法则：

- 几百~几万条数据、改**行为**不改**知识** → LoRA（r=8~32 起步，α=r，all linear）；
- 几万条以上、要注入新领域知识或新语言 → 全参（或先增量预训练再 SFT）；
- LoRA + RLHF/DPO 同样成立；DPO 场景下参考模型可直接取"挂 LoRA 之前的基座"——连参考模型都省了；
- RLHF 里用 LoRA 的另一个红利：参考模型与策略共享基座权重，四个模型的显存账瞬间轻两个（见 [RLHF 与 PPO](./rlhf.md)）。

## 延伸阅读

- LoRA: Low-Rank Adaptation of Large Language Models（Hu et al., 2021）
- QLoRA: Efficient Finetuning of Quantized LLMs（Dettmers et al., 2023）
- HuggingFace PEFT 文档
- 站内：[SFT](./sft.md)（LoRA 的主战场）· [数据并行与 ZeRO/FSDP](../distributed-training/data-parallel.md)（全参微调的显存怎么算）· Jev 开源复现里的 LoRA 实战：[GLiDE](/jev/open-source/glide)、[Kev](/jev/open-source/kev)
