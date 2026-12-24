---
sidebar_position: 1
title: 分布式训练综述
description: 大模型为什么必须分布式——显存账本 16 字节/参数、算力账 6ND，以及 DP/TP/PP/SP·CP/EP 五个并行维度的一张地图与通信原语速查
keywords: [分布式训练, 数据并行, 张量并行, 流水线并行, 序列并行, 专家并行, ZeRO, FSDP, AllReduce, AllToAll, MFU]
---

# 分布式训练综述：单卡装不下之后

:::note[这组文章的位置]
前置只要求 [Transformer 架构](/llm-basics/transformer)——知道 decoder block、注意力、FFN 长什么样就够了。这一组回答一个问题：**一个几百亿参数、几万亿 token 的模型，怎么摊到几十到上万张 GPU 上训练**。读完你应该能说清：五种并行各切什么、ZeRO 省的是哪一块、千卡集群的配置为什么长成那个样子。
:::

## 先算三笔账

### 显存账：7B 模型也要 112 GB

用 Adam + 混合精度训练时，每个参数背着 16 字节的固定开销：

| 项目 | 精度 | 字节/参数 |
| --- | --- | --- |
| 参数 | FP16 / BF16 | 2 |
| 梯度 | FP16 / BF16 | 2 |
| FP32 主权重（master weights） | FP32 | 4 |
| Adam 一阶动量 $m$ | FP32 | 4 |
| Adam 二阶动量 $v$ | FP32 | 4 |
| **合计** | | **16** |

7B 模型就是 $16 \times 7 = 112\text{ GB}$——已经超过一张 H100 的 80 GB；70B 是 **1.12 TB**。这还没算**激活**：前向的中间结果要留到反向用，大小约与 $\text{batch} \times \text{序列长} \times \text{hidden} \times \text{层数}$ 成正比，长上下文下轻松几十 GB。表里的 $m$、$v$ 是什么、为什么要背着它们，见[优化器](../gradient-optimizer/optimizers.md)；「前向 2、反向 4」的来由，见[反向传播](../gradient-optimizer/backpropagation.md)。

### 算力账：一张卡要跑到天荒地老

稠密 Transformer 每个 token、每个参数的训练计算量约 6 FLOPs（前向 2、反向 4）：

$$
C \approx 6\,N\,D
$$

$N$ 是参数量、$D$ 是 token 数。7B × 2T token：$C \approx 8.4\times10^{22}$ FLOPs。8 张 H100 的 BF16 稠密峰值合计约 $7.9\times10^{15}$ FLOP/s，满载要跑四个月，按 40% 利用率（MFU）算得 10 个月。不并行不行。

### 单层账：光分数据也不够

上千亿参数、超长序列、超大批量下，单个矩阵和单层激活本身就放不进一张卡。这时"每卡一份模型、喂不同数据"的数据并行不管用，必须把**同一个模型**切开放在多张卡上。

三笔账对应三种切法：切**数据**是数据并行，切**层内矩阵**是张量并行，切**层间**是流水线并行；ZeRO/FSDP 则是在数据并行内部把每张卡重复存的显存切掉。

## 五个并行维度：一张图看懂

![并行维度地图：① DP 每卡一份完整模型跑不同数据，每步梯度 AllReduce；② TP 把一层权重矩阵按列切到 4 卡，层内 AllReduce 激活；③ PP 把层按段分给 4 个 stage，micro-batch 流水流过；④ EP 把 MoE 专家分到不同卡，token 经 AllToAll 路由；⑤ SP/CP 把序列切成 4 段分给 4 卡，处理长上下文](/img/distributed-parallel-map.svg)

| 维度 | 切什么 | 通信粒度 | 典型放置 |
| --- | --- | --- | --- |
| **DP 数据并行** | 数据分片，每卡一份模型 | 每步 1 次梯度 AllReduce | 最外层，跨节点 |
| **ZeRO / FSDP** | DP 里重复的参数/梯度/优化器状态 | 每步 ReduceScatter + AllGather | 随 DP 走 |
| **TP 张量并行** | 单层矩阵按行/列切 | 每层 2 次 AllReduce（前向） | 节点内（NVLink） |
| **PP 流水线并行** | 按层切段，micro-batch 流水 | 只在 stage 边界 P2P，量小 | 跨节点 |
| **SP / CP 序列并行** | 序列维切开（长上下文） | 少量 AllGather / 环上 P2P | 视长度而定 |
| **EP 专家并行** | MoE 专家分到不同卡 | 每层 2 次 AllToAll | 可跨节点 |

## 通信原语速查

不管哪个维度，底层都是四个集合通信原语（以数据量 $V$ 计，$N$ 张卡）：

| 原语 | 做什么 | 环状实现通信量 | 用在哪 |
| --- | --- | --- | --- |
| **AllReduce** | 所有卡求和，每卡拿完整结果 | $\approx 2V$ | DP 梯度、TP 激活 |
| **ReduceScatter** | 求和后每卡只留自己的 $1/N$ | $\approx \frac{N-1}{N}V$ | ZeRO/FSDP 梯度归约 |
| **AllGather** | 每卡贡献 $1/N$，拼出完整数据 | $\approx \frac{N-1}{N}V$ | ZeRO/FSDP 取参数 |
| **AllToAll** | 每卡给其他每张卡各发一份 | 每卡发 $\frac{N-1}{N}V$ | EP 路由 token |

环状 AllReduce = ReduceScatter + AllGather，通信量与卡数几乎无关（这是它能扩展到千卡的原因）。原语的语义、环状推导与重叠技巧，展开见 [集合通信操作](./collectives.md)。

**带宽层级决定放置**：H100 的 NVLink 节点内双向 900 GB/s，InfiniBand 400 Gb/s 只有约 50 GB/s——相差近 20 倍。TP 每层都要通信、延迟敏感，所以待在节点内；PP 只在边界传小数据、DP 每步才同步一次，跨节点没问题。

## 阅读路线

1. **[集合通信操作](./collectives.md)**——四个原语（AllReduce / ReduceScatter / AllGather / AllToAll）的语义、环状实现与通信量公式、通信重叠技巧——后面每一篇都会用到
2. **[数据并行与 ZeRO/FSDP](./data-parallel.md)**——DDP 的梯度同步怎么做；ZeRO 三个 stage 分别切掉哪块显存（7B：112 GB → 38.5 → 26.25 → 14 GB）；FSDP 与 offload 怎么选
3. **[PyTorch FSDP 与 FSDP2](./fsdp.md)**——两代实现的机制拆解：FlatParameter 与 fully_shard / DTensor、关键配置（分片策略 / 混合精度 / 预取 / HSDP）、迁移建议
4. **[张量并行](./tensor-parallel.md)**——Megatron 列并行 / 行并行配对、attention 多头切分、每层通信账；为什么 TP 必须留在 NVLink 域；序列并行 SP 与上下文并行 CP
5. **[流水线并行](./pipeline-parallel.md)**——GPipe、1F1B、交错式 1F1B 的调度差异、气泡公式、micro-batch 怎么选
6. **[混合并行与工程实践](./practice.md)**——3D/4D 组装范例、MoE 专家并行、激活重计算、MFU 性能账本、框架选型与排障清单

先记住一条主线：**所有并行都在做同一件事——把显存、计算、通信这三笔账，分摊到不同层级的带宽域上**。

## 延伸阅读

- ZeRO: Memory Optimizations Toward Training Trillion Parameter Models（Rajbhandari et al., 2020）
- Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism（Shoeybi et al., 2019）
- GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism（Huang et al., 2019）
- Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM（Narayanan et al., 2021）
- 站内：[Transformer 架构](/llm-basics/transformer) · [LLaMA 系列架构](/models/meta/llama) · [DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3)
