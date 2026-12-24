---
sidebar_position: 7
title: 混合并行与工程实践
description: 把 TP/PP/DP/ZeRO/EP 拼成 3D/4D 并行——64 卡组装范例与显存账、MoE 专家并行与 AllToAll、激活重计算、MFU 性能账本（6ND）与排障清单、Megatron/DeepSpeed/FSDP 选型
keywords: [3D 并行, 4D 并行, 专家并行, EP, MoE, AllToAll, 激活重计算, gradient checkpointing, MFU, Megatron, DeepSpeed, FSDP, NCCL]
---

# 混合并行与工程实践：把维度拼起来，把账算明白

:::note[前置]
前面几篇分别讲了 [集合通信操作](./collectives.md)、[数据并行与 ZeRO/FSDP](./data-parallel.md)、[PyTorch FSDP 与 FSDP2](./fsdp.md)、[张量并行](./tensor-parallel.md)与[流水线并行](./pipeline-parallel.md)。这一篇把它们装到一起，再补上 MoE 时代的专家并行、激活重计算与性能度量。
:::

## 组装原则：每个维度待在擅长的带宽域

一句话版本：**TP 贴着最高速的互联（节点内 NVLink）→ PP 跨节点 → DP 放最外层 → MoE 把 EP 叠在节点之间**。

- TP 每层通信、延迟敏感 → 只在 NVLink 域内，典型 TP=8（8 卡节点）或 4；
- PP 只在 stage 边界传激活，量小 → 跨节点没问题，p 通常 2~16；
- DP 每步同步一次梯度（可叠 ZeRO-1 切优化器状态）→ 放最外层、跨节点；
- SP / CP 视序列长度叠在 TP 组或跨节点（见 [张量并行](./tensor-parallel.md)）；
- 一个 TP 组 × 一个 PP 组 = 一个**模型副本**（pipeline replica），DP 复制的正是它。

### 范例：64 卡怎么切

64 张卡 = 8 节点 × 8 卡，典型配置 **TP=8 × PP=2 × DP=4**：

- 节点内 8 卡做 TP=8（矩阵切 8 份，AllReduce 走 NVLink）；
- 上下两个节点串成 PP=2（stage 0 / stage 1，跨节点 P2P 传激活）；
- 剩下 4 列互为 DP=4（梯度 AllReduce 跨节点，可叠 ZeRO-1 再切优化器状态）。

![64 卡混合并行组装范例：8 个节点排成 2 行 × 4 列，每列上下两节点组成 PP=2 流水线，每行 4 列互为 DP=4 副本，每个节点内 8 卡做 TP=8](/img/3d-parallel-example.svg)

**显存粗算**（70B，不含激活）：参数 FP16 共 140 GB，按 TP×PP = 16 切 → 每卡 8.75 GB；梯度同量 8.75 GB；Adam 优化器状态 12Ψ = 840 GB，再按 DP=4 切（ZeRO-1）→ 每卡 13.1 GB；静态合计约 **30.6 GB**，80 GB 的卡上留给激活的余量充足。核心思路：**把 $16\Psi$ 的账分摊到 TP × PP × DP × ZeRO 四个分母上**。

## 专家并行 EP：MoE 的专属维度

MoE（Mixture of Experts）把 FFN 换成 E 个"专家"网络 + 路由器，每个 token 只激活 top-k 个专家：参数量随 E 涨（显存大头），计算量只随 k 涨——便宜的高容量。专家太多放不进一张卡，于是**专家并行（EP）**：E 个专家分到不同卡上。

- **每层两次 AllToAll**：dispatch（把 token 发给它选中的专家所在卡）和 combine（把结果送回原卡），数据量 $\propto$ 被路由的 token 数；
- **负载均衡**是头号难题：路由是动态的，某张卡被塞爆其余卡就空转。手段有容量因子（capacity factor）、辅助负载均衡损失、DeepSeek 系用偏置动态调路由等；
- **与 TP 的分工**：TP 把每个专家的矩阵切开，EP 把不同专家分到不同卡。EP 的通信比 TP 更宽容（每层两次，可跨节点），所以能做到几十路；
- **现实案例**：DeepSeek-V3 在 2048 张 H800 上训练，用 **PP + 跨节点 64 路 EP + ZeRO-1/DP，没有用 TP**；Llama 3 405B（16,384 张 H100）是稠密模型的 3D 并行——TP=8（节点内）+ PP=16 + DP=128，长上下文阶段再叠 CP。没有万能配方，只有和模型结构匹配的切法。

## 激活重计算（gradient checkpointing）

数据并行、FSDP、张量/流水线并行这几篇省的都是静态显存（参数/梯度/优化器），激活是另一座山：前向每个中间结果都要留到反向，量和 $b \times s \times h \times L$ 成正比，长序列下几十 GB。

做法：前向只保存每层（或每段）的**输入**，反向算到这一段时把前向重算一遍。显存从 $O(L)$ 降到 $O(L/v)$（$v$ 个分段，典型取 $\sqrt{L}$ 量级），代价是多一次前向：

$$
C_{\text{重计算}} \approx 6ND + 2ND = 8ND \quad (+33\%\text{ 计算})
$$

更精细的是选择性重计算（只重算 attention 的 $O(s^2)$ 部分，不重算便宜的线性层）；FlashAttention 则根本不落盘 $s \times s$ 的注意力矩阵。

## 性能账本：MFU

训练 FLOPs 记账用 $C \approx 6ND$，**MFU**（Model FLOPs Utilization）把实际吞吐和硬件峰值对齐：

$$
\text{MFU} = \frac{6\,N\,D}{T \times P_{\text{peak}}}
$$

例：70B × 15T token，8,192 张 H100（稠密 BF16 峰值约 989 TFLOP/s/卡）。总算力 $6\times70\times10^9\times15\times10^{12} = 6.3\times10^{24}$ FLOPs，硬件峰值合计 $8.1\times10^{18}$ FLOP/s：100% MFU 要 9 天，40% MFU 要 22.5 天。大规模稠密预训练的 MFU 常见落在 35%~55%。

**MFU 低怎么查**：

| 症状 | 大概率原因 | 对策 |
| --- | --- | --- |
| SM 空转、TP 通信占比高 | TP 跨了节点 / micro-batch 太小 | TP 收回节点内；调大 $b_{\text{micro}}$ |
| 流水线气泡大 | $m$ 相对 $p$ 太小 | 增大 $m$ 或启用 interleaved |
| OOM 但算力利用率尚可 | 激活或临时缓冲峰值 | 激活重计算、减小 $b_{\text{micro}}$、检查 wrap 粒度 |
| 吞吐抖动、个别卡慢 | 慢节点 / 网络拥塞 / EP 负载不均 | 查 NCCL 拓扑、专家均衡 |
| 通信和计算串行 | 没做重叠 | 梯度分桶、ZeRO-3 参数预取、通信/计算流分离 |

常看的指标：NCCL 通信耗时占比、各 stage 耗时是否均衡、GPU 利用率曲线、显存峰值分解。工具：PyTorch Profiler、Nsight Systems、Megatron 的 throughput 日志。

## 框架与选型

| 框架 | 覆盖的维度 | 适合场景 |
| --- | --- | --- |
| **Megatron-Core / Megatron-LM** | TP + PP + DP + SP + CP + EP + ZeRO-1 | 百卡以上预训练，性能标杆 |
| **DeepSpeed** | ZeRO-1/2/3、Offload、PP、MoE | 中大规模，显存优化优先，配置友好 |
| **[PyTorch FSDP2（DTensor）](./fsdp.md)** | DP 分片（等价 ZeRO-3）+ 混合精度 | 原生、生态整合好，几百卡以内的微调/继续预训练 |
| **组合** | Megatron 管 TP/PP/EP + FSDP/ZeRO 管 DP | 超大集群常见 |

选型经验：

- 单机 ≤8 卡：DDP；装不下上 FSDP / ZeRO-2/3；
- 32~256 卡：FSDP / ZeRO-2/3 为主，显存紧叠 TP=2/4；
- 数百到数千卡：Megatron 系 3D/4D + 激活重计算 + 通信重叠；MoE 再加 EP。

## 常见坑清单

- 改并行配置后 **global batch 悄悄变了**（DP/PP 都会改变每步 token 数）→ 学习率、步数全歪。先锁 global batch 再分维度；
- 梯度累积忘了 `no_sync()`，或 loss 归一化写错（应按 token 加权，不该简单除以累积步数）；
- FSDP / ZeRO-3 没按层 wrap → 第一步 AllGather 全量参数直接 OOM；
- FP16 梯度做 AllReduce 有溢出风险 → 用 BF16 或 FP32 reduce；
- TP 度超过 GQA 的 KV 头数 → KV 只能复制，收益打折；
- 只看能不能跑、不看带宽域是谁 → 跨节点 TP 能跑但很慢；
- 扩容后 MFU 反降：气泡、通信、负载不均都会随规模放大，$m$ / $b_{\text{micro}}$ / TP 要重新调。

## 延伸阅读

- ZeRO: Memory Optimizations Toward Training Trillion Parameter Models（Rajbhandari et al., 2020）
- Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism（Shoeybi et al., 2019）
- Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM（Narayanan et al., 2021）——1F1B、interleaved、3D 并行与 MFU
- GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism（Huang et al., 2019）
- Llama 3 Herd of Models（Meta, 2024）——4D 并行与训练基础设施
- DeepSeek-V3 Technical Report（2024）——EP/PP/无 TP 的极限配置
- 站内：[Transformer 架构](/llm-basics/transformer) · [LLaMA 系列架构](/models/meta/llama) · [DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3) · [基座模型总览](/models/)
