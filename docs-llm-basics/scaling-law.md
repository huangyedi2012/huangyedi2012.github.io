---
sidebar_position: 3
title: Scaling Law
description: 算力、参数与数据的账本——Kaplan 幂律、Chinchilla 计算最优、推理优先的过训练、数据上限与重复、涌现争论，以及把账算到自己训练上的清单
keywords: [Scaling Law, Kaplan, Chinchilla, 计算最优, 过训练, 6ND, 涌现能力, 数据上限, 多 epoch, 数据受限]
---

# Scaling Law：算力、参数与数据的账本

:::note[位置]
前置：[Transformer 架构](/llm-basics/transformer)。$C \approx 6ND$ 这笔账在 [分布式训练综述](/llm-training/distributed-training/overview)里已经出现；这一篇讲它的"分配问题"——**给定算力预算，参数量 N 和数据量 D 怎么分**。
:::

## 一条经验规律：损失是幂律

Kaplan et al.（OpenAI, 2020）发现：语言模型的测试损失与参数量 $N$、数据量 $D$、训练算力 $C$ 之间，在**对数-对数坐标上是直线**：

$$
L(N) \propto N^{-\alpha_N}, \qquad L(D) \propto D^{-\alpha_D}, \qquad L(C) \propto C^{-\alpha_C}
$$

跨约 7 个数量级都成立。这意味着两件事：

- **可预测**：用小模型测出几条曲线，就能外推"花 100 倍算力大概能得到什么"——训练还没开始，结局已经大致写好；
- **存在最优分配**：给定 $C$，让 $L$ 最小的 $(N, D)$ 组合是唯一的——钱怎么花是一门课。

## Kaplan：更大的模型更划算

Kaplan 的结论是"**模型优先**"：同一份算力，先堆参数，数据少给一点也不太亏。按这个配方，GPT-3 时代的模型普遍"数据欠喂"——175B 的 GPT-3 只训了约 300B token。

## Chinchilla：修正——N 与 D 要同比例

DeepMind（Hoffmann et al., 2022）用同一套代码、同一份数据管线重跑了几十个不同规模的模型，修正结论：**N 与 D 要同比例增长**，计算最优的比例约为

$$
D \approx 20\,N
$$

（每参数 20 个 token。）同一个预算，Chinchilla 用 70B + 1.4T token 在评测上胜过了更大的 Gopher（280B）——"越大越好"的信仰第一次被定量打脸。注意这里最优的是**训练算力**，即"这笔训练钱花得值"。

## 推理优先：故意"过训练"

Chinchilla 最优 ≠ 总成本最优。把 8B 小模型喂 15T token（约为计算最优值的百倍）：

- 训练侧：多花算力——但小模型训练本来就便宜；
- 推理侧：8B 的 serving 成本不到 70B 的 1/8。

**训练一次、推理千万次**，摊到每一次请求上，总成本反而更低——Llama 3（8B × 15T）就是这个策略。结论：**部署量大的模型按推理成本重配这笔账**；只有一次性使用的模型才按计算最优来。

## 数据上限与重复

高质量数据是稀缺的，token 预算想加而数据不够怎么办：

- **重复（multi-epoch）**：同一份数据训多个 epoch 的收益递减但不为零——Muennighoff et al.（2023）的结论是前几个 epoch 的重复近似新数据，之后边际收益快速下降，4 epoch 左右是常用参考点；
- **合成数据**：用强模型造数据扩展边界——质量过滤仍然必须，并要防"模型自食其尾"的分布坍缩；
- **配比也有 scaling 行为**：代码 / 数学 / 多语言的占比对小模型的推理能力影响显著（见[预训练的数据流水线](/llm-training/pretraining)）。

## 涌现能力：真涌现还是度量问题

"能力在某个规模突然出现"是很流行的叙事。Schaeffer et al.（2023）泼了盆冷水：很多"涌现"来自**不可分的评测指标**——exact match 错一个字就是 0 分，换成分段连续的指标，曲线其实是平滑增长的。两种视角都有价值：它提醒你别迷信"跨过某个参数量就会魔法觉醒"；同时确实存在小模型完全做不到、需要长链条推理的任务。更稳妥的说法：**可控性与可用性在某个规模后显著改善，而"突变"的形状取决于你用什么尺子量。**

## 对实践的指导

1. **先定预算 $C$**（卡数 × 天数 × MFU），换算 $N \cdot D = C/6$；
2. **定 N**：按部署量重配——量大就偏小 + 过训练，量小接近 $20N$；
3. **数据稀缺时**：先解决数据管线与配比（见[预训练](/llm-training/pretraining)），再谈扩大 N；
4. **小模型消融外推**：配比、清洗、超参在 1B~7B 上验证后再放大；
5. **训练中拟合曲线**：定期保存 checkpoint 的 loss 对 $D$ 作图，确认在 scaling 曲线的预期轨道上——偏航即报警。

## 延伸阅读

- Scaling Laws for Neural Language Models（Kaplan et al., 2020）
- Training Compute-Optimal LLMs（Hoffmann et al., 2022）
- Scaling Laws for Neural Language Models Revisited（Besiroglu et al., 2024）——Kaplan 与 Chinchilla 差异的调和
- Scaling Data-Constrained Language Models（Muennighoff et al., 2023）——重复数据
- Are Emergent Abilities of LLMs a Mirage?（Schaeffer et al., 2023）
- 站内：[分布式训练综述](/llm-training/distributed-training/overview)（$6ND$ 与 MFU 的训练账）· [预训练](/llm-training/pretraining)（数据流水线与配方）· [混合并行与工程实践](/llm-training/distributed-training/practice)（把训练跑起来的工程账）
