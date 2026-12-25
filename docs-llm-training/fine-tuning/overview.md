---
sidebar_position: 1
title: 后训练综述
description: 为什么预训练出的基座还不是助手——SFT 教行为、RLHF/PPO 与 DPO 做偏好对齐、GRPO/RLVR 靠可验证奖励，外加 LoRA/QLoRA 参数高效路线；一张流程图一张对照表
keywords: [后训练, post-training, SFT, RLHF, PPO, DPO, GRPO, RLVR, 奖励模型, LoRA, QLoRA, 对齐]
---

# 后训练综述：从基座到助手

:::note[这组文章的位置]
前置：[Transformer 架构](/llm-basics/transformer)；"训练跑在几张卡上"这件事见 [分布式训练专题](../distributed-training/overview.md)。这一组回答：**预训练出来的基座模型，怎么变成听指令、合人类偏好、能做数学和代码的助手**。读完你能分清 SFT / RLHF / PPO / DPO / GRPO 各自解决什么、互相什么关系，以及什么时候 LoRA 就够。
:::

## 基座 ≠ 助手

预训练的目标是"预测下一个 token"。拿这个问题问基座模型——"法国的首都是哪里？"——它很可能接着续写出更多问题，因为它见过的语料里这句话后面通常跟着一堆 FAQ。基座会**说话**，但不会**当助手**：不听指令、不知道何时停止、输出不合人类偏好（有用 / 诚实 / 无害）。补上这些的过程统称**后训练**（post-training），也就是"对齐"。

## 三条主线一张图

![后训练流水线：基座模型先经 SFT（指令+高质量回答、只对回答计交叉熵）学会对话行为；偏好对齐有两条路——经典 RLHF 先训 Bradley-Terry 奖励模型再用 PPO（策略/参考/奖励/价值四个模型）做在线强化学习，工程替代是 DPO 直接在离线偏好对上优化（只需策略+参考两个模型）；数学/代码任务走 GRPO + RLVR，用可验证奖励与组内相对优势；所有路线都可全参训练或挂 LoRA/QLoRA 只训低秩增量](/img/post-training-pipeline.svg)

## 一张表对照

| 方法 | 优化信号 | 需要的模型 | 一句话 |
| --- | --- | --- | --- |
| **SFT** | 人类示范（回答的交叉熵） | 1 个 | 教格式与行为，一切的地基 |
| **RLHF (PPO)** | 学习出来的奖励模型（在线采样） | 4 个：策略/参考/奖励/价值 | 效果上限高，工程最重 |
| **DPO** | 离线偏好对（chosen/rejected） | 2 个：策略/参考 | 跳过 RM 与采样，稳定省事 |
| **GRPO / RLVR** | 可验证奖励（规则/测试） | 2~3 个 | 数学/代码的时代答案 |
| **LoRA / QLoRA** | （附着于以上任意一种） | 1 + 低秩适配器 | 冻结基座，只训 0.x% 参数 |

## 阅读路线

1. **[SFT：监督微调](./sft.md)**——chat template 与 loss mask、数据质量 > 数量（LIMA 的 1,000 条）、灾难性遗忘
2. **[RLHF 与 PPO](./rlhf.md)**——Bradley-Terry 奖励模型、KL 惩罚、四个模型的显存代价、reward hacking
3. **[DPO 及变体](./dpo.md)**——两步推导、β 的作用、IPO/KTO/ORPO/SimPO、与 PPO 对比
4. **[GRPO 与可验证奖励](./grpo.md)**——组内相对优势替掉价值模型、RLVR 的奖励构成、DeepSeek-R1 的启示
5. **[参数高效微调](./peft.md)**——LoRA 公式与超参、QLoRA 的 4-bit NF4、LoRA vs 全参怎么选
6. **[ms-swift 训练框架](../training-frameworks/ms-swift.md)**——把上面的方法落到命令行：一条数据流穿到底、五分钟 LoRA 微调上手、命令速查、v4 / v5 对照与框架选型

一段话串起来：**SFT 用人类示范教"怎么说话"；RLHF 用人类偏好教"说什么更好"，经典实现是奖励模型 + PPO；DPO 发现偏好信号可以直接改写进策略的损失里，不用训 RM 也不用在线采样；GRPO 把奖励换成可验证的规则（答案对不对、测试过不过），用组内相对优势替掉价值模型。所有这些都可以全参训练，也可以挂 LoRA 只训增量。**

## 延伸阅读

- InstructGPT: Training language models to follow instructions with human feedback（Ouyang et al., 2022）——SFT → RM → PPO 三段式的出处
- LIMA: Less Is More for Alignment（Zhou et al., 2023）——1,000 条精选数据微调 65B
- DPO: Direct Preference Optimization（Rafailov et al., 2023）
- DeepSeekMath（Shao et al., 2024）——GRPO 出处；DeepSeek-R1（2025）——RLVR 范式
- QLoRA: Efficient Finetuning of Quantized LLMs（Dettmers et al., 2023）
- 站内：[Transformer 架构](/llm-basics/transformer) · [分布式训练专题](../distributed-training/overview.md) · [损失函数专题](../loss-functions/overview.md)
