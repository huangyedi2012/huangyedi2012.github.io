---
sidebar_position: 3
title: RLHF 与 PPO
description: 经典 RLHF 三步走——SFT 起步、Bradley-Terry 奖励模型、PPO + KL 惩罚；四个模型的显存代价、β 与参考模型的作用、reward hacking；为什么它效果上限最高也最重
keywords: [RLHF, PPO, 奖励模型, Bradley-Terry, KL 惩罚, 参考模型, reward hacking, InstructGPT, 优势估计]
---

# RLHF 与 PPO：按人类偏好对齐的经典路线

:::note[前置]
[后训练综述](./overview.md)、[SFT](./sft.md)；KL 散度见[交叉熵与 KL](../loss-functions/cross-entropy.md)。
:::

RLHF（Reinforcement Learning from Human Feedback）的标准流程来自 InstructGPT（Ouyang et al., 2022）：

1. **SFT** 起步（上一章）；
2. 用人类偏好数据训一个**奖励模型（RM）**；
3. 用 **PPO** 以 RM 的分数为信号，强化学习微调策略。

## 第一步：把"比较"变成分数——奖励模型

让标注员给回答打绝对分很难且不一致，让他们**比较两个回答哪个更好**容易得多。奖励模型学的是把"成对比较"变成标量分。Bradley-Terry 模型假设：人类选 $y_w$（win）胜过 $y_l$（lose）的概率只取决于分差：

$$
P(y_w \succ y_l \mid x) = \sigma\!\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)
$$

最大化这个似然，得到 RM 的损失：

$$
\mathcal{L}_{\text{RM}} = -\log \sigma\!\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)
$$

RM 通常就是基座（或 SFT 模型）换一个标量输出头，对**整条回答**打一个分（不是逐 token）。

## 第二步：PPO 微调策略

把"生成一条回答"看成动作序列，以 RM 分数为回报做强化学习。直接最大化 $r$ 会崩——模型会学到各种钻空子的写法（冗长、堆砌、讨好）把 RM 分数刷高，语言能力反而坏掉。所以在目标里加 **KL 惩罚**，把策略拴在 SFT 参考模型旁边：

$$
\max_{\pi_\theta}\ \mathbb{E}_{x \sim \mathcal{D},\ y \sim \pi_\theta(\cdot|x)}\big[r_\phi(x, y)\big] - \beta\, D_{\mathrm{KL}}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)
$$

- $\pi_{\text{ref}}$ 是冻结的 SFT 模型，充当"别走太远"的锚；
- $\beta$ 控制"对齐强度 vs 不跑偏"的权衡，常见 0.01~0.1，按目标 KL 动态调。

更新用 PPO 的 clipped surrogate：逐 token 计重要性比 $\rho_t = \pi_\theta(o_t \mid \cdot) / \pi_{\text{old}}(o_t \mid \cdot)$，优势 $A_t$ 由价值模型 + GAE 估计：

$$
\mathcal{L}^{\text{PPO}} = -\,\mathbb{E}\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,\ 1{-}\epsilon,\ 1{+}\epsilon)\, A_t\big)\Big], \qquad \epsilon \approx 0.2
$$

工程上通常把 KL 逐 token 计入 reward（每个 token 减 $\beta \log \rho_t$ 的 KL 项），而不是只在回合末扣总分。

## 代价：一个 step 同时养四个模型

| 模型 | 大小 | 干什么 | 是否训练 |
| --- | --- | --- | --- |
| 策略 $\pi_\theta$ | 同基座 | 生成 + 更新 | ✅ |
| 参考模型 $\pi_{\text{ref}}$ | 同基座 | 提供 KL 锚点 | 冻结 |
| 奖励模型 $r_\phi$ | 常与基座同量级 | 给整条回答打分 | 冻结 |
| 价值模型 $V$ | 同基座 | 估计优势 $A_t$ | ✅ |

70B 模型跑 PPO：显存里要同时放 **4 个 70B 级模型**（2 训 2 冻），rollout 又是逐 token 自回归、天然慢——这就是 RLHF 出了名地贵与难调的原因。省显存的常见手法：参考模型与策略共享权重 + LoRA（参考就是"挂 LoRA 之前的基座"）、奖励模型量化、用 vLLM 做离线 rollout 引擎；多卡怎么排布见[分布式训练实践](../distributed-training/practice.md)。

## Reward hacking：优化什么就得到什么

RM 只是人类偏好的**有损代理**。PPO 会精确地找到它的漏洞：越来越长的回答、固定的"总之/综上"句式、自信但错误的陈述……缓和手段：调大 β、RM 集成与持续更新、补充偏好数据、限制生成长度——或者干脆换路线（[DPO](./dpo.md) / [GRPO](./grpo.md)）。

## 什么时候还值得用 PPO

- **有在线探索需求**：希望模型在训练中生成新回答并获得反馈，而不是只拟合一批固定偏好数据；
- **效果上限优先**：社区共识是调好的 PPO 上限更高——代价是方差大、调参重；
- 已有成熟的 RM 与 RL 基建。

## 延伸阅读

InstructGPT（Ouyang et al., 2022）、Learning to summarize（Stiennon et al., 2020）、PPO（Schulman et al., 2017）。站内：[DPO 及变体](./dpo.md)、[GRPO 与可验证奖励](./grpo.md)。
