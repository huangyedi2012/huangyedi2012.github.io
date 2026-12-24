---
sidebar_position: 1
title: 解码策略
description: 从概率分布到下一个 token——Greedy、温度、top-k / top-p、重复惩罚与 beam search 的取舍；解码为什么是访存密集任务；实践参数速查与可复现性提醒
keywords: [解码策略, greedy, sampling, temperature, top-k, top-p, nucleus sampling, min-p, 重复惩罚, beam search, seed, 可复现]
---

# 解码策略：从概率分布到下一个 token

:::note[前置]
[Transformer 架构](/llm-basics/transformer)——知道每一步模型输出的是**整个词表上的 logits**、KV Cache 在缓存历史 token 的 K/V。
:::

模型每一步输出的不是 token，是**整个词表上的 logits**。解码策略回答的是：怎么从这个分布里挑出下一个 token。同一个模型，解码策略不同，回答可以完全不同——**调参先调解码，再谈微调**。

## Greedy：永远选最大

每步取概率最高的 token。确定性最强，适合代码、数学、事实问答；但容易陷入重复循环——最大概率路径是固定的，一旦走进环里就出不来（"好的，好的，好的……"）。

## 温度 T：控制分布的形状

logits 先除以 T 再做 softmax：

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

- $T \to 0$：分布尖锐化，行为退化到 greedy；
- $T = 1$：原始分布；
- $T > 1$：更平坦，低概率 token 被更多选中——更有"创造力"，也更容易胡说。

注意温度只改**形状**，不保证质量：它让低概率 token 有机会出场，而低概率 token 被选中是双向的——可能是灵感，也可能是胡说。

## 截断：top-k 与 top-p

- **top-k**：只在概率前 k 个 token 里重新归一化采样。k 小（如 20）限制多样性，k = 0 表示不截断；
- **top-p（nucleus）**：取累计概率 ≥ p 的**最小集合**再归一化（Holtzman et al., 2020）。分布尖锐时候选自动变少、平坦时自动变多——比固定 k 更自适应，是当前的默认推荐（p = 0.9 ~ 0.95）；
- **min-p**：以"最高概率 token 的比例"为门槛——模型很确定时接近 greedy、犹豫时保住长尾，作为 top-p 的补充近年流行。

## 惩罚：别复读

- **重复惩罚（repetition penalty）**：已出现的 token，其 logits 除以（或减去）一个惩罚系数；
- **frequency / presence penalty**：按出现次数 / 是否出现过，线性压 logits（OpenAI 风格参数）。

对话场景轻微惩罚能减少复读；**代码与数学要慎用**——变量名、运算符、样板结构的重复是合法且必要的。

## Beam Search：为什么生成任务不用

保留概率最高的 B 条序列，最后选整体得分最高的。翻译、摘要这类"有参考答案"的任务历史上用它；**开放生成里它产出的文本又长又雷同**——人类偏好的是"合理且多样"，不是"全局概率最高"（那往往是四平八稳的套话）。加上算力 ×B，对话与创作场景几乎不用。

## 解码是逐 token 的：与推理性能的关系

自回归解码一次只出一个 token，每一步都要读**全部权重与 KV Cache**——这是访存密集（memory-bound）任务，GPU 算力大量闲置。它决定了推理优化的两个主战场：KV Cache 管理、连续批处理（把多请求的解码步骤拼在一起跑，用算力换吞吐）——都是本栏目后续文章的主题。而需要多候选时（如 self-consistency 采 N 条推理），解码吞吐需求直接 ×N——"采样 64 条"在工程上是要认真算账的决定。

## 实践速查

| 场景 | temperature | top-p / top-k | 备注 |
| --- | --- | --- | --- |
| 代码 / 数学 | 0 ~ 0.3 | top-p 0.9~1.0 | 可直接 greedy；防复读可加轻微惩罚 |
| 事实问答 / 抽取 | 0 ~ 0.3 | top-p 0.9 | 确定性优先 |
| 日常对话 | 0.7 ~ 1.0 | top-p 0.9 | 默认档 |
| 创意写作 / 头脑风暴 | 1.0 ~ 1.3 | top-p 0.95 或放开 top-k | 接受更多随机 |
| 需要可复现 | 任意 | 固定 seed + greedy 或固定采样参数 | 见下方的提醒 |

**可复现性提醒**：固定 seed 只是必要条件——可复现 = 同 seed + 同参数 + 同权重 + 同上下文，且推理后端开启确定性计算；批处理与并行会让浮点求和顺序不定，跨批次不可复现是常态。

## 延伸阅读

- The Curious Case of Neural Text Degeneration（Holtzman et al., 2020）——nucleus sampling 出处
- HF Transformers 文档：generation strategies（各参数的精确语义）
- 站内：[Transformer 架构](/llm-basics/transformer) · [GRPO 与可验证奖励](/llm-training/fine-tuning/grpo)（一个 prompt 采 N 条推理的训练用法）
