---
sidebar_position: 5
title: GRPO 与可验证奖励
description: DeepSeek 的 GRPO 怎么用组内相对优势替掉价值模型——目标函数、RLVR 的奖励构成（对答案/跑测试/格式）、GRPO vs PPO vs DPO 对比、DeepSeek-R1 的范式启示
keywords: [GRPO, RLVR, 可验证奖励, 组相对策略优化, DeepSeekMath, DeepSeek-R1, 规则奖励, PPO 对比]
---

# GRPO 与可验证奖励：数学和代码的时代

:::note[前置]
[RLHF 与 PPO](./rlhf.md)——PPO 的 clipped 目标和价值模型的作用。
:::

RLHF 时代的纠结是"奖励模型像不像人类"；数学和代码任务给了更干净的路：**答案可以程序化验证**——数学比对最终答案、代码跑单元测试、格式用正则查。这就是 **RLVR**（Reinforcement Learning with Verifiable Rewards，可验证奖励的强化学习）。跑 RLVR 的主流优化器是 DeepSeek 在 DeepSeekMath（Shao et al., 2024）里提出的 **GRPO**（Group Relative Policy Optimization，组相对策略优化）。

## GRPO：用"组内相对"替掉价值模型

PPO 的优势 $A_t$ 靠 value/critic 模型 + GAE 估计——critic 和策略一样大，训练又贵又不稳。GRPO 的做法：**同一个问题采一组 G 个回答，用组内分数归一化当优势**：

$$
A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}
$$

一个问题答得比"组平均水平"好就是正优势，差就是负优势——组均值天然充当了 baseline，价值模型整个省掉。同一组内所有 token 共享 $A_i$（不做逐 token 的 credit assignment）。目标函数沿用 PPO 的 clip 形状，加上对参考模型的 KL（无偏估计逐 token 计）：

$$
\mathcal{J}_{\text{GRPO}} = \mathbb{E}\!\left[ \frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min\!\big(\rho_{i,t} A_i,\ \mathrm{clip}(\rho_{i,t},\, 1{-}\epsilon,\ 1{+}\epsilon)\, A_i\big) - \beta\, \mathbb{D}_{\mathrm{KL}}\big(\pi_\theta \| \pi_{\text{ref}}\big) \right]
$$

省掉 value 模型：显存少一个基座量级的模型，管线简单一大截。代价：每个 prompt 要采 G 个回答（组越大优势估计越稳，常见 G = 8~64），单步算力更高——所以它最适合**回报稀疏但可验证**的任务。

## 奖励从哪来（RLVR）

- **准确性**：数学题从 `\boxed{}` 里抽出最终答案比对；代码跑单元测试；知识题对照标准答案；
- **格式**：推理模型常要求"先思考后作答"的结构（如 `<think>` 标签），用正则查——DeepSeek-R1 的规则奖励就是"答案正确性 + 格式合规"两项；
- **与 RM 的关键区别**：规则奖励**对就是对、错就是错**，不存在"拟合人类口味的代理误差"，也就没有经典意义上的 reward hacking；但会出现新的"钻规则空子"——比如答案蒙对过程全错。对冲手段：过程奖励（PRM）、格式奖励、多次采样投票（self-consistency）。

## GRPO vs PPO vs DPO

| | PPO | GRPO | DPO |
| --- | --- | --- | --- |
| 优化信号 | RM 分数（在线采样） | 可验证奖励或 RM（组采样） | 离线偏好对 |
| 价值模型 | 要（与策略同大） | 不要（组内归一化替代） | 不要 |
| 同屏模型 | 4（策略/参考/奖励/价值） | 2~3（规则奖励时无 RM） | 2 |
| 单 prompt 成本 | 1 条 rollout | G 条 rollout | 无采样 |
| 适合 | 开放域偏好对齐 | 数学/代码等可验证任务 | 离线偏好数据 |

一句话：**有可验证的答案 → GRPO / RLVR 是当前性价比最高的后训练路线**；开放对话偏好 → [DPO](./dpo.md)；上限优先且有 RL 基建 → PPO。

## DeepSeek-R1 的启示

- **R1-Zero**：直接在基座上跑 GRPO + 纯规则奖励——不用 SFT 起步、不用 RM。训练中自发涌现出长链推理、反思（"等等，我再查一下"）与自我验证，且推理能力随训练步数持续增长。代价：可读性差、语言混杂；
- **R1 正式版**：先少量冷启动 SFT（保证可读）→ 推理 RL → 拒绝采样生成推理数据 → 再 SFT → 全场景（含人类偏好）RLHF/DPO 收尾；
- 这基本定义了 2025 年以后推理模型的训练范式：**RLVR 负责能力，SFT/DPO 负责可用性**。

## 延伸阅读

DeepSeekMath（Shao et al., 2024，GRPO 出处）、DeepSeek-R1（2025）、DeepSeek-V3 技术报告（训练工程）、站内：[RLHF 与 PPO](./rlhf.md)、[DPO 及变体](./dpo.md)、[Jev 训练管线：RLHF / RLVR / RLCD 三条后训练路径的对照](/jev/training/training-pipeline)。
