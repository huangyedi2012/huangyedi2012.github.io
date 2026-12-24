---
sidebar_position: 4
title: DPO 及其变体
description: DPO 怎么把 RLHF 目标改写成一条直接在偏好对上的损失——从最优策略反解奖励、β 的作用、IPO/KTO/ORPO/SimPO 变体速查、与 PPO 的工程对比与选型
keywords: [DPO, 直接偏好优化, Bradley-Terry, IPO, KTO, ORPO, SimPO, β, 参考模型, 离线偏好]
---

# DPO：跳过奖励模型，直接优化偏好

:::note[前置]
[RLHF 与 PPO](./rlhf.md)——知道 RLHF 目标"奖励 − β·KL"的形状即可，不需要真的跑过 PPO。
:::

PPO 难：要训奖励模型、要在线采样、还要养一个价值模型。DPO（Direct Preference Optimization，Rafailov et al., 2023）证明了一件漂亮的事：**RLHF 的目标函数有闭式最优解；把它代回 Bradley-Terry 偏好模型，奖励可以整体消掉**——剩下一条只依赖策略与参考模型的分类式损失。

## 两步推导

RLHF 目标是"最大化奖励，同时与参考模型保持 KL 距离"：

$$
\max_{\pi}\ \mathbb{E}_{y \sim \pi}\big[r(x, y)\big] - \beta\, D_{\mathrm{KL}}\big(\pi \| \pi_{\text{ref}}\big)
$$

**第一步**：这个 KL 约束目标有解析最优解，反解出奖励：

$$
\pi^*(y|x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y|x)\, \exp\!\left(\frac{r(x,y)}{\beta}\right)
\quad\Longleftrightarrow\quad
r(x,y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)
$$

**第二步**：把 $r$ 代回 Bradley-Terry 偏好概率 $P(y_w \succ y_l) = \sigma(r_w - r_l)$，配分函数 $Z(x)$ 在差里直接消掉：

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} \;-\; \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right)
$$

直觉：**拉开"策略 / 参考"的对数概率比**——被偏好的回答相对参考模型变概率更高，被拒绝的更低。参考模型提供 KL 锚：没有它，两个 log-ratio 可以同时涨到天上，等于没有约束、退化成普通的正负样本分类。

## 实操要点

- **数据**：与 RM 相同的成对偏好数据（prompt, chosen, rejected）；一次前向把 chosen 和 rejected 都过一遍，取 4 组对数概率；
- **β 的作用**：β 大 → 紧贴参考模型，稳但学得少；β 小 → 偏离远、对齐强但容易过优化。常用 0.05~0.5，从 0.1 起步；
- **相对 PPO 的省**：不训 RM、不在线采样、没有 value 模型——同屏模型从 4 个降到 2 个，训练管线与 SFT 一样稳定，是开源界偏好对齐的事实默认；
- **弱点是"离线"**：只能学数据集里见过的偏好分布，对训练中模型新犯的错没有纠正机会；且损失会同时压低 rejected、抬升 chosen，调不好会连好回答一起降（生成质量退化、长度失衡）——这些正是各变体的出发点。

## 变体速查

| 变体 | 改了什么 | 解决什么 |
| --- | --- | --- |
| **IPO** | log-sigmoid 换成平方形式，对 chosen 的概率提升设上限 | DPO 过拟合——过快把 chosen 概率推向 1 |
| **KTO** | 不配对：单条样本只标 好 / 坏（Kahneman-Tversky 价值函数） | 线上只有 👍/👎 的二值反馈数据 |
| **ORPO** | 把 SFT 与偏好优化合成一步，用 odds ratio 惩罚 rejected | 免参考模型、免两阶段，省流程 |
| **SimPO** | 免参考模型，用序列平均 log-prob + 目标边际 | 再省一个参考模型，长度更可控 |

## DPO vs PPO vs GRPO：怎么选

| | PPO | DPO | GRPO（见[下一篇](./grpo.md)） |
| --- | --- | --- | --- |
| 信号来源 | RM（在线采样） | 离线偏好对 | RM 或可验证奖励（组采样） |
| 同训/同载模型 | 4 | 2 | 2~3 |
| 单 prompt 成本 | 1 条 rollout | 无采样 | G 条 rollout |
| 稳定性 | 难调 | 稳 | 中 |
| 适合 | 上限优先、有基建 | 有偏好数据、要省事 | 数学 / 代码等可验证任务 |

选型一句话：有高质量成对偏好 + 想省事 → **DPO**；只有单条正负反馈 → KTO；数据少想一步到位 → ORPO；数学/代码有可验证答案 → **GRPO/RLVR**；追求上限且有 RL 基建 → PPO。

## 延伸阅读

- DPO: Your Language Model is Secretly a Reward Model（Rafailov et al., 2023）
- IPO: A General Theoretical Paradigm to Understand Learning from Human Preferences（Azar et al., 2023）
- KTO: Model Alignment as Prospect Theoretic Optimization（Ethayarajh et al., 2024）
- ORPO（Hong et al., 2024）· SimPO（Meng et al., 2024）
- 站内：[RLHF 与 PPO](./rlhf.md) · [GRPO 与可验证奖励](./grpo.md)
