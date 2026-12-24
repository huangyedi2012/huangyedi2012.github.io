---
sidebar_position: 6
title: 流水线并行
description: 按层切段把模型分给多个 GPU，用 micro-batch 填满流水线——GPipe、1F1B、交错式 1F1B 的调度差异与显存对比、气泡比例公式 (p-1)/(m+p-1)、micro-batch 数怎么选、stage 负载均衡
keywords: [流水线并行, PP, GPipe, 1F1B, interleaved 1F1B, micro-batch, 气泡, bubble, 流水线调度]
---

# 流水线并行：按层切开，用 micro-batch 填满空泡

:::note[前置]
[张量并行](./tensor-parallel.md) 切的是层内矩阵；这一篇切的是**层与层之间**。前置：[Transformer 架构](/llm-basics/transformer)、[分布式训练综述](./overview.md)。
:::

TP 把一层切开，但每卡仍要跑完整的层数，且每层都有 AllReduce。当模型有几十上百层、集群有几十个节点时，更省事的切法是：**按顺序把层切成几段，每个 stage 放一段**。这就是流水线并行（Pipeline Parallelism, PP）。

## 朴素切分：利用率只有 1/P

把 L 层切成 P 段放 P 张卡，数据从 stage 0 顺序流到 stage P-1。任一时刻只有一张卡在干活，其余全在等——利用率 1/P，等于买了 P 倍的卡只用了一张。

## GPipe：把 batch 切小，让流水动起来

GPipe 的做法：把 global batch 切成 m 个 **micro-batch**，依次灌进流水线——stage 0 算完 micro-batch 0 立刻把激活发给 stage 1，自己接着算 micro-batch 1……所有 micro-batch 的前向做完后，再统一做反向。

- **优点**：逻辑简单，梯度等价（m 个 micro-batch 的梯度累积 = 整批的梯度）；
- **缺点**：反向要等**所有**前向结束 → 必须同时保存 m 份 micro-batch 的激活，显存随 m 涨；
- 流水线填满和排空时总有卡空转，这段空白叫**气泡（bubble）**。

气泡占总时间的比例：

$$
\frac{T_{\text{bubble}}}{T_{\text{total}}} = \frac{p - 1}{m + p - 1}
$$

$p$ = stage 数，$m$ = micro-batch 数。直觉：把流水线填满需要 $p-1$ 个时间步，干完所有活需要 $m+p-1$ 步。

## 1F1B：前向反向交替，激活显存有界

GPipe 的痛点是"先攒 m 个前向"。1F1B（one-forward-one-backward）让每个 stage 热身后**交替执行一个前向、一个反向**：

1. **热身**：stage 先连续做最多 p 个前向，把流水线填满；
2. **稳态**：每做一个新 micro-batch 的前向，就做一个最早可做 micro-batch 的反向；
3. **收尾**：把剩余反向做完。

效果：同时在飞（in-flight）的 micro-batch 数有上界（≈ p），激活显存从 $O(m)$ 降到 $O(p)$，**不再随 micro-batch 数增长**；气泡比例与 GPipe 相同 $(p-1)/(m+p-1)$。这是今天 Megatron 系训练的默认调度。

![流水线调度对比（4 个 stage、6 个 micro-batch）：GPipe 先连续做完 6 个前向再统一反向，中间空泡明显且要保存全部激活；1F1B 热身后前向反向交替，气泡集中在两端、在飞 micro-batch 有界](/img/pipeline-1f1b.svg)

## 交错式 1F1B（interleaved / virtual pipeline）

气泡的根源是"填满流水线要 p-1 步"。交错式把每个 stage 的层再拆成 $v$ 段（虚拟 stage），按交错方式分配：比如 4 张卡每卡拿 2 段，卡 0 拿第 1、5 段，卡 1 拿第 2、6 段……一个 micro-batch 在各段之间跳，相当于把流水线"折叠"了 $v$ 次，气泡被摊薄：

$$
\frac{T_{\text{bubble}}}{T_{\text{total}}} = \frac{p - 1}{m \cdot v + p - 1}
$$

代价：每卡权重仍是 $v$ 段（显存略增）、stage 间 P2P 通信次数 ×v、调度更复杂。Megatron 的 interleaved 1F1B 就是它。

## 气泡之外：micro-batch 数 m 怎么选

- **气泡要小**：想压到 5% 以内，$m \gtrsim 19(p-1)$——p=8 需要 m ≥ 133；
- **显存要够**：1F1B 下激活 ≈ p 个 micro-batch 的量，$m$ 受 $b_{\text{micro}}$、序列长、stage 层数约束；
- **连锁关系**：$B_{\text{global}} = b_{\text{micro}} \times m \times N_{\text{DP}}$。通常先定 global batch 和显存允许的最大 $b_{\text{micro}}$，倒推出 m；
- 工程上常见 $m$ 在几十到上百，$p$ 在 4~16；interleaved 下 $m$ 还要是 $v$ 的整数倍。

## 通信与负载的细节

- **P2P 通信量很小**：每个 stage 边界每个 micro-batch 只传一份激活 $b\,s\,h$，一次 send/recv——和 TP 每层 AllReduce 完全不是一个量级，所以 **PP 可以放心跨节点**（走普通 InfiniBand 即可）；
- **stage 负载均衡**：每个 stage 分到的层数要一致，但首尾 stage 还要扛 embedding / final norm / LM head / loss，实际常让首尾少放一层，或把 embedding 挪到最后一 stage；
- **与 DP/TP 正交**：TP 组内算同一份数据，PP 组把 TP 组按层串起来，剩下的卡做 DP——这就是 3D 并行，下一篇组装；
- **loss 归一化**：m 个 micro-batch 的 loss 要按 token 数加权平均，别简单除以 m（各 micro-batch token 数可能不同）。

## 三种调度对照

| 调度 | 气泡比例 | 在飞激活 | P2P 次数 | 备注 |
| --- | --- | --- | --- | --- |
| GPipe | $\frac{p-1}{m+p-1}$ | $O(m)$ | 1× | 简单，显存随 m 涨 |
| 1F1B | $\frac{p-1}{m+p-1}$ | $O(p)$ | 1× | 现代默认 |
| interleaved 1F1B | $\frac{p-1}{m\cdot v+p-1}$ | $O(p\cdot v)$ 量级 | $v$× | 气泡更小，通信/显存有代价 |

下一篇：[混合并行与工程实践](./practice.md)——把 TP、PP、DP、ZeRO、EP 装到同一个集群上。
