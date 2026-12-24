---
sidebar_position: 2
title: 集合通信操作
description: 集合通信原语详解——AllReduce / ReduceScatter / AllGather / AllToAll / Broadcast 的语义、环状实现与每卡通信量公式；它们分别出现在 DP/ZeRO/TP/PP/EP 的哪一步；NCCL 与通信重叠
keywords: [集合通信, AllReduce, ReduceScatter, AllGather, AllToAll, Broadcast, NCCL, 环状算法, bus bandwidth, 通信重叠]
---

import RingAllReduce from '@site/src/components/RingAllReduce';

# 集合通信操作：所有并行维度的"汇率"

:::note[前置]
[分布式训练综述](./overview.md)。这一篇是综述里"通信原语速查表"的展开——五个原语的语义、实现与通信量公式。后面每一篇里出现的每一次通信，都是这几个操作之一。
:::

一张卡再快，等通信就是白等。分布式训练里的每一次同步——DP 的梯度、ZeRO 的参数、TP 的激活、PP 的边界激活、EP 的 token——最终都落在少数几个集合通信原语上。理解它们的语义和通信量，就理解了每个并行维度的"汇率"。

## 先分两类：点对点与集合通信

- **点对点（P2P）**：`send` / `recv`，一张卡发给另一张卡。流水线并行的 stage 边界只做这件事；
- **集合通信（collective）**：一组卡**共同参与**、结果由全体决定的操作——本篇主角。

## 四个核心原语

以 N = 4 张卡、每卡数据量 $V$ 为例。所有卡**同时参与、同时拿到结果**——每个原语都用一组具体数字演算，见各小节配图。

### AllReduce：人人都拿到"和"

![AllReduce 数字示例（N=4）：操作前 GPU0 到 GPU3 分别持有 0.1、0.2、0.3、0.4，对四份数据求和后每张卡都拿到 1.0，求平均的话再除以 4；每卡收发约 2V——四个原语里最贵；环状实现 = ReduceScatter + AllGather。用于 DP 梯度同步、TP 前向激活](/img/collectives-allreduce.svg)

$$
X_i \mapsto \sum_{j=1}^{N} X_j \quad (\text{每张卡都拿到完整结果})
$$

DP 的梯度同步（各卡的梯度求平均）、TP 的前向激活（各卡的行并行部分和求和）都是它。环状实现下每卡收发 $\approx 2V$——是四个原语里最贵的。

注意 AllReduce **只做求和，不做平均**——求平均发生在原语之外（loss 缩放或更新前 ÷ N），这也是 [数据并行](./data-parallel.md)里 $g = \frac{1}{N}\sum g_i$ 与"一次 AllReduce"并不矛盾的原因。

### ReduceScatter：求和 + 切分

![ReduceScatter 数字示例（N=4）：操作前 GPU0 到 GPU3 分别持有梯度 [1,2,3,4]、[2,3,4,5]、[3,4,5,6]、[4,5,6,7]，对四份梯度求和得 [10,14,18,22]，按位置切成四段后每卡只拿属于自己的那段——GPU0 拿 [10]、GPU1 拿 [14]、GPU2 拿 [18]、GPU3 拿 [22]；每卡收发约 V，比全量求和省一半。用于 ZeRO 与 FSDP 的梯度归约](/img/collectives-reducescatter.svg)

求和之后不做完整广播，而是把结果切开——**每卡只保留属于自己的 1/N**：

$$
X_i \mapsto \left(\sum_{j=1}^{N} X_j\right) \text{ 的第 } i \text{ 段}
$$

ZeRO 与 FSDP 的梯度归约用的就是它：每张卡只留自己负责更新那部分参数的梯度，正好是优化器 step 需要的输入。每卡收发 $\approx V$。

### AllGather：拼回完整

![AllGather 数字示例（N=4）：操作前 GPU0 到 GPU3 分别只持有层参数的一段 [w0]、[w1]、[w2]、[w3]，拼合后每张卡都拿到完整向量 [w0,w1,w2,w3]，这一层算完立刻释放；每卡收发约 V，是 ReduceScatter 的逆操作。用于 ZeRO-3 与 FSDP 前向取参数、序列并行的布局转换](/img/collectives-allgather.svg)

ReduceScatter 的逆操作：每卡贡献自己的 1/N，收齐后每卡都拿到完整向量。ZeRO-3 / FSDP 前向取参数（逐层 AllGather 参数分片）、序列并行的布局转换都靠它。每卡收发 $\approx V$。

### AllToAll：按目的地重排

![AllToAll 数字示例（N=4）：操作前每卡的缓冲里是 4 个 token 及其目标专家所在卡——GPU0 为 [a→0, b→1, c→2, d→3]，GPU1 为 [e→0, f→1, g→2, h→3]，GPU2 为 [i→0, j→1, k→2, l→3]，GPU3 为 [m→0, n→1, o→2, p→3]；按目的地重排后 GPU0 收到 [a, e, i, m]，GPU1 收到 [b, f, j, n]，GPU2 收到 [c, g, k, o]，GPU3 收到 [d, h, l, p]；每卡收发约 V，每层两次 dispatch / combine。用于 MoE 专家并行的 token 路由](/img/collectives-alltoall.svg)

每张卡把自己的缓冲区按目标卡切成 N 份，第 $j$ 份发给第 $j$ 张卡。它**不是**求和或拼接，是纯粹的"重新路由"——所以是 MoE 专家并行的标配（dispatch 把 token 发给专家所在卡、combine 送回来），DeepSpeed-Ulysses 也用它转换序列/头切分布局。每卡收发 $\approx V$。

### 还有一对单主角操作

- **Broadcast**：一份完整数据复制给所有卡（初始化时把 rank 0 的参数广播出去）——例：rank 0 的初始化参数是 [0.5, −1.2]，操作后 4 张卡都是 [0.5, −1.2]；
- **Reduce**：求和但只在一张卡（root）出结果——例：4 张卡的验证 loss 分别是 0.8、0.9、0.7、1.0，Reduce 后只有 GPU0 拿到均值 0.85。

## 环状实现：为什么能扩展到千卡

**Ring AllReduce 是 ReduceScatter + AllGather 两个阶段沿环接力。** 它的对手盘是两条"想当然"的路——先看它们为什么走不通：

| 方案 | 做法 | 为什么不行 |
| --- | --- | --- |
| **星型聚合** | 所有卡把梯度发给一张聚合卡，它求和后再发回去 | 聚合卡要收发 $2V(N-1)$——随 N 线性爆炸，带宽立刻被打爆 |
| **两两直连** | 每对卡之间直接互换 | 需要 $N(N-1)/2$ 条链路，物理上不存在 |

### Ring 的机制：切成 N 块，沿环接力

把要同步的 $V$ 切成 N 块，N 张卡首尾相连成环（卡 0 → 卡 1 → … → 卡 N−1 → 卡 0），**每张卡只和左右两个邻居说话**：

| 阶段 | 步数 | 每步每卡做的事 | 结束状态 |
| --- | --- | --- | --- |
| **ReduceScatter** | N−1 | 把手里的一块发给右邻，同时从左邻收一块**累加**进本地 | 每卡攒出**某一块**的完整和（不同卡攒的是不同的块） |
| **AllGather** | N−1 | 发 1 块、收 1 块（这次是纯复制，不再累加） | 每卡攒齐全部 N 块的和 = 完整结果 |

下面的演示用同一组数字（GPU0 = [1,2,3,4]，其余每格 +1）把 6 步拆成一帧一帧——用按钮逐步点着看：每个格子下方的小字显示这一步的加法是怎么算的（灰格 = 部分和，橙格 = 本步刚累加/收到，绿格 = 完整和）：

<RingAllReduce />

以 N = 4 为例走一遍 ReduceScatter。记卡 i 的第 k 块数据为 $x_{i,k}$，看**块 0** 的旅程：

- **第 1 步**：每卡把自己的块 0 发给右邻。右邻把它与本地累加——卡 1 的块 0 变成 $x_{0,0} + x_{1,0}$，卡 2 的块 1 变成 $x_{1,1} + x_{2,1}$，卡 3 的块 2 变成 $x_{2,2} + x_{3,2}$，卡 0 的块 3 变成 $x_{3,3} + x_{0,3}$；
- **第 2 步**：把这些"两卡部分和"继续发给右邻——每张卡上的对应块都变成三卡之和；
- **第 3 步**：再传一次——卡 3 上的块 0 变成四卡之和 $S_0 = x_{0,0} + x_{1,0} + x_{2,0} + x_{3,0}$。**块 0 的 ReduceScatter 完成**。

四块的旅程相互错开一步：3 步走完时，卡 0 持有 $S_1$、卡 1 持有 $S_2$、卡 2 持有 $S_3$、卡 3 持有 $S_0$——4 个块的完整和分散在 4 张卡上，**ReduceScatter 完成**。AllGather 阶段把这些完整和沿环再传 3 步（这次是复制，不再累加），每卡拼齐全部 4 块，得到完整结果。

这个流程有两个性质是"扩展到千卡"的全部秘密：

- **每条链路负载均等**：每卡一收一发，没有热点卡，任何一段链路都不会先饱和；
- **累加随路进行**：一块在环上走过 N−1 张卡，每站加一次本地贡献——不需要任何中心节点。

### 通信量与时间：为什么与卡数无关

$$
T_{\text{AllReduce}} \approx \underbrace{2(N-1)}_{\text{步数}} \times \frac{V/N}{\text{带宽}} = \frac{2V\,(N-1)}{N \times \text{带宽}}
$$

每卡总收发 $= 2V \cdot \frac{N-1}{N} \approx 2V$：

- **每卡的通信时间几乎不随 N 变**——N 从 8 涨到 4096，只是从 $1.75V$ 涨到 $\approx 2V$；
- 而每卡的**计算量**随卡数摊薄（N 卡各算 1/N）——两头一合，系统总吞吐 ∝ N，这就是"线性扩展"的来源。对比星型方案：聚合卡的收发量随 N 线性爆炸，永远先饱和。

### 算一笔具体的账（N = 8，V = 1 GB 梯度）

每卡总收发 = 2 × 1 GB × 7/8 = **1.75 GB**：

| 互联 | 有效带宽 | AllReduce 耗时 |
| --- | --- | --- |
| NVLink（节点内，H100 标称 900 GB/s） | ~450 GB/s | ≈ 4 ms |
| InfiniBand 400 Gb/s（跨节点） | ~50 GB/s | ≈ 35 ms |

同样一次梯度同步，跨节点比节点内慢一个数量级——这就是"TP 留在节点内、DP / PP 放跨节点"的定量依据（见[张量并行](./tensor-parallel.md)与[混合并行与工程实践](./practice.md)）。

### Tree、分层与 NCCL

- **Tree（树形）**：小消息时延迟主导（ring 要走 2(N−1) 跳），tree 只需 $\log_2 N$ 跳——NCCL 对小消息自动选 tree；
- **分层（hierarchical）**：跨节点时先在节点内 NVLink ring 归约，再由每节点的一个代表在节点间做 ring——跨网流量只与**节点数**成正比，而不是 GPU 数；
- **NCCL 自动选择**：按拓扑（NVLink / PCIe / IB 层级）与消息大小挑算法与路径，训练代码不需要手动指定；NVSwitch 系统还支持在交换机内做归约（NVLS）；
- **busbw**：NCCL 报告的折算带宽（AllReduce 乘 $\frac{N}{2(N-1)}$ 还原成互联等效带宽），用于横向比较硬件——8 卡 H100 节点内 allreduce 的 busbw 实测通常在 300~500 GB/s 量级。

## 通信量公式表

| 原语 | 语义 | 每卡收发（数据量 $V$，$N$ 卡） | 出现在 |
| --- | --- | --- | --- |
| **AllReduce** | 全体求和，每卡完整 | $\approx 2V$ | DP 梯度；TP 激活 |
| **ReduceScatter** | 求和后各留 $1/N$ | $\approx V$ | ZeRO / FSDP 梯度归约 |
| **AllGather** | 拼出完整向量 | $\approx V$ | ZeRO-3 / FSDP 取参数；SP |
| **AllToAll** | 按目的地重排 | $\approx V$ | EP dispatch / combine；Ulysses |
| **Broadcast** | $1 \to N$ 复制 | $\approx V$ | 初始化广播权重 |
| **P2P send/recv** | 点对点 | $=$ 数据量 | PP stage 边界 |

BF16/FP16 下 $V$ = 元素数 × 2 字节。同样的操作，消息切得越碎、单条越小，延迟占比越高。

## 它们出现在哪一步（全系列串联）

- **DP**：反向结束 → 梯度 **AllReduce**（或 ZeRO 的 ReduceScatter + AllGather）；
- **ZeRO-1/2**：**ReduceScatter** 梯度 → **AllGather** 更新后的参数；
- **ZeRO-3 / FSDP**：逐单元 **AllGather** 参数（前向、反向各一次）+ **ReduceScatter** 梯度；
- **TP**：每层 2 次 **AllReduce**；开 SP 后换成 **ReduceScatter + AllGather**（字节数不变）；
- **PP**：stage 边界 **P2P** send / recv；
- **EP**：每层 **AllToAll** dispatch / combine。

## 重叠：把通信藏进计算里

通信量大不可怕，怕的是"干等"。标准手法：

- **梯度 bucket**：反向逐层产出梯度，装满一个 bucket 就异步 AllReduce，与后续层的反向计算重叠（DDP 默认行为）；
- **参数预取**：ZeRO-3 / FSDP 让下一个单元的 AllGather 与当前单元的计算重叠；
- **TP + SP 的 RS/AG** 与矩阵乘重叠（Megatron 的 overlap 选项）；
- 独立通信 stream + 事件同步，让 NCCL 与计算核并行跑。

## 实用工具与排障

```python
import torch, torch.distributed as dist
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

t = torch.ones(4, device="cuda") * rank
dist.all_reduce(t)                        # 每卡都拿到 sum(0..3)
out = torch.empty(1, device="cuda")
dist.reduce_scatter_tensor(out, t)        # 每卡拿到 1/world 份的和
full = torch.empty(4, device="cuda")
dist.all_gather_into_tensor(full, out)    # 每卡拼回完整向量
```

- `NCCL_DEBUG=INFO`：看选中的算法、拓扑与是否掉到 P2P 回退；
- `nccl-tests` 的 `all_reduce_perf`：实测 busbw，验证 NVLink / IB 是否跑满标称；
- PyTorch Profiler：看**通信时间占比**——它是 MFU 损失的第一嫌疑。

## 常见坑

- **小消息碎片化**：通信拆得太碎，延迟主导、带宽跑不满；
- **FP16 梯度直接 AllReduce**：跨卡求和易溢出，用 BF16 或 FP32 reduce；
- **跨节点拓扑没对齐**：网卡绑定错、走错网段，带宽远低于标称；
- **NCCL 卡死/超时**：常见原因是某个 rank 没进入同一个集合调用（逻辑分支不一致）——集合通信要求所有 rank 以相同顺序参与；
- **忘做重叠**：通信与计算串行，吞吐直接打对折。

## 延伸阅读

- NVIDIA NCCL 文档与 `nccl-tests`
- Bringing HPC Techniques to Deep Learning（Baidu Ring AllReduce 博客，2017）——环状 AllReduce 的经典讲解
- torch.distributed 文档
- 站内：[分布式训练综述](./overview.md) · [数据并行与 ZeRO/FSDP](./data-parallel.md) · [张量并行](./tensor-parallel.md) · [混合并行与工程实践](./practice.md)
