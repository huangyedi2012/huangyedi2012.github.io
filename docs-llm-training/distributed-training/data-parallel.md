---
sidebar_position: 3
title: 数据并行与 ZeRO/FSDP
description: 从 DDP 的梯度 AllReduce 讲到 ZeRO-1/2/3 的显存分片（7B 模型 8 卡每卡静态显存 112GB → 38.5 → 26.25 → 14GB 的完整算账）、通信量对比、offload 与 FSDP 的对应关系
keywords: [数据并行, DP, DDP, ZeRO, ZeRO-1, ZeRO-2, ZeRO-3, FSDP, ReduceScatter, AllGather, 梯度累积, offload]
---

# 数据并行与 ZeRO/FSDP：把重复的显存切掉

:::note[前置]
[分布式训练综述](./overview.md) 的三笔账与通信原语；[Transformer 架构](/llm-basics/transformer) 不用重读，知道模型是一层层叠起来的即可。
:::

数据并行（Data Parallelism, DP）是最好理解的并行：**每张卡放一份完整模型，喂不同的数据，最后把梯度对齐**。它让吞吐随卡数线性上涨，但完全不解决"单卡装不下模型"。这一篇讲清两件事：DDP 的梯度同步到底怎么做；ZeRO 和 FSDP 如何在数据并行的框架里，把每张卡上重复的那几份显存切掉。

## 朴素数据并行：对齐梯度

N 张卡各拿一份模型副本 $\theta$，各自吃一个数据分片算出梯度 $g_i$，然后全局求平均：

$$
g = \frac{1}{N}\sum_{i=1}^{N} g_i, \qquad \theta \leftarrow \theta - \eta\, g
$$

只要每步结束后大家的 $\theta$ 还是同一个值，这个平均值就和"用 1 张大卡一次算 N 份数据"完全等价。（AllReduce 这个原语只做求和；除以 N 由框架在 loss 缩放或更新前完成——见[集合通信操作](./collectives.md)。）

### DDP 的工程细节

PyTorch 的 DDP（DistributedDataParallel）把上面两件事做得相当高效：

- **通信量**：一步一次 AllReduce，环状算法每卡收发约 $2\Psi$ 字节（$\Psi$ = 梯度总字节数；FP16 下 7B 模型梯度是 14 GB，即每卡每步收发约 28 GB），与卡数几乎无关（AllReduce 的语义与环状实现见[集合通信操作](./collectives.md)）；
- **通信-计算重叠**：反向传播是逐层算的，DDP 把梯度按 bucket（默认约 25 MB）切块，一个 bucket 满了立刻起一个异步 AllReduce，和后面的反向计算并行；
- **梯度累积**：micro-batch 连跑 $k$ 步再同步一次。累积期间用 `no_sync()` 关掉同步，最后一步再一起 AllReduce——省掉中间步的通信。

有效批量的关系（后面反复用到）：

$$
B_{\text{global}} = B_{\text{micro}} \times k_{\text{accum}} \times N_{\text{DP}}
$$

## 瓶颈：每张卡都扛着一模一样的 112 GB

回到[综述](./overview.md)的显存账：混合精度 + Adam 下每参数 16 字节，其中**优化器状态占 12 字节（75%）**、参数和梯度各 2 字节。7B 模型：参数 14 GB + 梯度 14 GB + 优化器状态 84 GB = 112 GB。

问题在于：数据并行里 N 张卡**存着一模一样的这些状态**——每张卡都有完整的参数、梯度和优化器状态。ZeRO 的出发点就一句话：**既然重复，那就别存**。

## ZeRO 三阶段：把 16Ψ 逐块切掉

记 $\Psi$ = 参数量按"每参 1 字节"计的字节数（7B 模型 $\Psi = 7\text{ GB}$，70B 是 70 GB）。DDP 每卡静态显存是 $16\Psi$。

![ZeRO 三阶段显存对比（7B 模型、8 卡、单位 GB）：DDP 每卡 112 GB（参数 14 + 梯度 14 + 优化器 84）；ZeRO-1 切优化器后 38.5 GB；ZeRO-2 再切梯度后 26.25 GB；ZeRO-3 连参数也切，只剩 14 GB](/img/zero-stages-memory.svg)

### ZeRO-1：切优化器状态

**优化器状态按卡数分 N 份**，每张卡只维护自己那 1/N 份参数的 Adam 状态。参数和梯度仍各存一份完整副本（$2\Psi + 2\Psi$）：

$$
M_{\text{ZeRO-1}} = 2\Psi + 2\Psi + \frac{12\Psi}{N} = 4\Psi + \frac{12\Psi}{N}
$$

一步的流程：反向得到梯度 → **ReduceScatter** 把梯度归约到各自的 shard（每卡只留自己负责的那 1/N）→ 各卡用本地优化器状态更新自己那份参数 → **AllGather** 把更新后的参数拼回完整副本。通信量 = ReduceScatter $\Psi$ + AllGather $\Psi$ = $2\Psi$，**与 DDP 的 AllReduce 持平**——ZeRO-1 几乎白赚 75% 的优化器显存。

:::note[ZeRO-1 为什么不增加通信]
Adam 的更新是**逐元素**的：$\theta_i \leftarrow \theta_i - \eta\,\hat m_i/(\sqrt{\hat v_i}+\epsilon)$，每个参数的更新只依赖它自己的 $p, g, m, v$，参数之间没有耦合。梯度归约后，每片参数的平均梯度是全局唯一的——DDP 里 N 张卡拿着同样的输入把同一个更新算 N 遍，纯属冗余；ZeRO-1 只是把这 N 遍里多余的 N−1 遍去掉，少算少存，天然不需要通信来"协商"。

一致性也不是白来的：**输入一致靠 ReduceScatter**（各卡拿到自己那片参数的唯一平均梯度），**模型一致靠更新后的 AllGather** 拼回完整参数。这两步恰好凑成 $2\Psi$，与 DDP 的 AllReduce 等价（AllReduce 本身 = ReduceScatter + AllGather，见[集合通信操作](./collectives.md)）。

两件后续的事可以由此看懂：其一，优化器状态最"便宜"可切——它只在 step 那一刻被持有者消费一次；而参数在前向、反向处处被消费，所以 ZeRO-3 一切参数就得逐层 AllGather。其二，这套"免费去重"的前提是更新逐元素无耦合，Adam/SGD/AdamW 都满足；换成有跨参数依赖的优化器（如利用层间 Fisher 相关性的 K-FAC），更新一片就得要别人的信息，这套分片就不成立了。
:::

### ZeRO-2：再切梯度

梯度也按 N 份分。反向时直接 ReduceScatter 归约成各自的梯度 shard，不再保存完整梯度：

$$
M_{\text{ZeRO-2}} = 2\Psi + \frac{2\Psi}{N} + \frac{12\Psi}{N} = 2\Psi + \frac{14\Psi}{N}
$$

通信还是 ReduceScatter + AllGather $\approx 2\Psi$，依然与 DDP 持平。

:::note[ZeRO-2 为什么也不增加通信]
省的是显存，不是通信；通信一分不多，是因为 DDP 的 AllReduce 里有一半开销本来就可以省。AllReduce = **ReduceScatter + AllGather**，两半每卡各 $\Psi$，两代实现的前一半完全相同，差别全在后一半：

| | ReduceScatter（归约，每卡 $\Psi$） | AllGather（扩散，每卡 $\Psi$） | 每卡合计 |
| --- | --- | --- | --- |
| DDP | 平均梯度切片 | 拼回**完整平均梯度** | $2\Psi$ |
| ZeRO-2 | 平均梯度切片 | 拼回**完整新参数** | $2\Psi$ |

DDP 拼回完整平均梯度是为了算更新——但更新结果全局唯一，N 张卡算的是同一个结果，这半个 $\Psi$ 的全部作用就是把同一份"原料"抄送给 N 张卡、支持 N 遍重复计算。ZeRO-2 把这笔钱挪给本来就非花不可的支出：每步必须把新参数扩散出去，下一轮 forward 才有的用。

把 ZeRO-2 的一步完整走一遍（$N=4$，参数切成 P0–P3，GPU i 负责 Pi）：
1. **反向**：每卡照常算出全部梯度，反向计算一点不省；
2. **ReduceScatter**：bucket 攒满即异步发起、与反向计算重叠，每卡只留下自己那段平均梯度（GPU0 拿到 P0 的），其余三段求和完即丢（数字示例见[集合通信操作](./collectives.md)）——完整平均梯度从未在任何一张卡上凑齐；
3. **step**：GPU0 用本地优化器状态把 P0 更新为 P0′，四张卡各更新各的；
4. **AllGather**：P0′–P3′ 拼成完整新参数，人人拿全，下一轮照常开始。

两个容易误解的点：其一，"别的卡没有 P0 的梯度，会不会漏更新？"不会——每片参数只有一个负责人，梯度恰好发到负责人手里，一致性在参数端由 AllGather 补齐，不在梯度端。其二，"能不能再省，只通信 $\Psi$？"不能——每步至少一次梯度归约加一次新参数扩散，$2\Psi$ 是下限；到 ZeRO-3 连参数也切、要按层取参数，才真正涨到 $3\Psi$。顺带划清与 ZeRO-1 的边界：ZeRO-1 沿用 all-reduce 语义，每卡仍短暂持有完整平均梯度、更新完自己那片后丢弃；ZeRO-2 让全量梯度彻底消失——差别只在显存，通信账完全相同。
:::

### ZeRO-3：连参数也切

参数按层分片，每张卡只存 1/N。前向算到某一层时 **AllGather 这一层的参数**（用完立刻丢掉）；反向再从各持有者 AllGather 参数算梯度，梯度用 ReduceScatter 归约回 shard：

$$
M_{\text{ZeRO-3}} = \frac{16\Psi}{N}
$$

显存随卡数线性下降，7B 模型 8 卡只剩 14 GB。代价是每步通信量涨到约 **$3\Psi$**（前向一次 AllGather + 反向一次 AllGather + 反向一次 ReduceScatter），约为 ZeRO-2 的 1.5 倍；而且每层都要 AllGather，对延迟更敏感。

:::note[ZeRO-3 的通信操作，一步走全]
参数也切了，通信就从"每步两三次"变成"逐层反复发生"。一步完整走一遍（$N$ 卡、$L$ 层，每层参数 $\Psi/L$，GPU i 持有每层的第 i 段）：
1. **前向（逐层）**：算第 l 层前先 **AllGather** 凑齐这一层的完整参数（每卡收发 $\Psi/L$）→ 前向计算 → **立刻丢掉参数**，只留激活；
2. **反向（逐层，逆序）**：算第 l 层梯度前**再 AllGather 一次**——前向用完就丢了，得重新凑 → 算出这层的梯度 → **ReduceScatter** 归约到持有者手里 → 再次丢掉参数；
3. **step**：每卡本地更新自己的参数 shard，**零通信**；也没有"更新后拼参数"的收尾 AllGather——下一轮前向的逐层 AllGather 顺带就把新参数扩散出去了。

每卡通信合计：前向 AllGather $\Psi$ + 反向 AllGather $\Psi$ + 反向 ReduceScatter $\Psi$ = $3\Psi$。对比 ZeRO-2 的 $2\Psi$，多出的恰好是**反向那次参数 AllGather**：前向用完就丢，等于花一次重复 AllGather，换参数显存从 $2\Psi$ 降到 $2\Psi/N$。

真正要小心的不是总量而是**次数**：一次步里集合通信从两三次变成约 $2L$ 次 AllGather 加逐层 ReduceScatter，单次消息小、延迟占比高，必须靠**预取**让第 l+1 层的 AllGather 与第 l 层的计算重叠，否则全部串行化。显存与通信之间还有个旋钮可拧：前向用完的参数不丢、留到反向用完再丢（FSDP 的 `reshard_after_forward=False`，见 [PyTorch FSDP 与 FSDP2](./fsdp.md)），反向 AllGather 省掉了，代价是参数常驻 $2\Psi$ 显存。
:::

### 一张表算清

7B 模型、8 卡（不含激活）：

| 配置 | 每卡静态显存 | 7B（$\Psi=7$） | 70B（$\Psi=70$） | 每步通信量 | 一句话 |
| --- | --- | --- | --- | --- | --- |
| DDP | $16\Psi$ | 112 GB | 1120 GB | $\approx 2\Psi$ | 什么都不切 |
| ZeRO-1 | $4\Psi + 12\Psi/N$ | 38.5 GB | 385 GB | $\approx 2\Psi$ | 切优化器状态 |
| ZeRO-2 | $2\Psi + 14\Psi/N$ | 26.25 GB | 262.5 GB | $\approx 2\Psi$ | 再切梯度 |
| ZeRO-3 | $16\Psi/N$ | 14 GB | 140 GB | $\approx 3\Psi$ | 参数也切 |

注意：**激活显存不在表里**——ZeRO 切的是模型状态，激活要靠[激活重计算](./practice.md)等别的办法。另外通信量说的是字节数：ZeRO-3 的通信**次数**多得多（每层都 AllGather），实际性能对网络更敏感。

## 卸载到 CPU：ZeRO-Offload 与 ZeRO-Infinity

切分（ZeRO-1/2/3）的前提是 N 张卡**合起来**装得下。装不下时还有更激进的一招：把状态挪出显存。显存外的两级存储容量大一个量级，带宽却逐级跳水：PCIe x16 只有 16~64 GB/s，CPU DRAM 数百 GB/s，NVMe 单盘只有个位数 GB/s（好在可加盘横向扩），对比 HBM 的 TB/s 级。所以外移只有一条原则：**按"动得多频繁"分层**——每步只在 step 动一次的优化器状态最该外移，每步全量更新一次的梯度次之，前向反向逐层都要用的参数尽量留，激活则根本不能外移、只能重算。这个顺序恰好与 ZeRO 的切分顺序一致：先切走 75% 的优化器状态，Offload 是切分的自然延伸。

![一台训练机的存储金字塔与数据通路：GPU 计算核心（SM）一体封装直连 HBM 显存（40~140 GB、1~3 TB/s），fp16 参数、激活、通信 bucket 常驻于此，ZeRO-1/2/3 切的就是这里的冗余；GPU 与 CPU 之间过 PCIe 总线（x16，16~64 GB/s）这条窄路；CPU DRAM（256 GB~1 TB、数百 GB/s）存放 ZeRO-Offload 下沉的优化器状态和梯度；NVMe 固态盘（几 TB、单盘 2~7 GB/s、加盘可横向扩）是 ZeRO-Infinity 的溢出层。同机 GPU 之间走 NVLink（约 600~900 GB/s，不经 CPU/PCIe），跨机走网卡+网络（12~50 GB/s）。offload 原则：每步只动一次的状态往下放，每层都要用的留在 HBM](/img/hw-storage-pyramid.svg)

还有一点不变：**外移的只有状态和 step 计算，前向反向永远在 GPU**。CPU 接手的是 Adam 的逐元素标量循环——算量 $O(\Psi)$ 但每步只跑一次，慢一点也能被下一轮前向掩盖。

### ZeRO-Offload：优化器状态和梯度搬到 CPU

在 ZeRO-1 的基础上，把每卡的 $12\Psi/N$ 优化器状态放进 CPU DRAM；fp16 梯度也不在显存里等聚合，反向攒满一个 bucket 就异步搬下去。一步的流程：

1. **前向/反向**：GPU 照常，fp16 参数每卡一份完整副本（$2\Psi$）；
2. **梯度外移**：bucket 经 PCIe 进 CPU DRAM，与后续反向计算重叠——显存里不留完整梯度；
3. **归约与更新都在 CPU**：梯度平均与 fp32 Adam step 在 CPU 完成（经网卡/NVLink，与反向计算重叠），每卡只更新自己那 1/N，算完 cast 回 fp16；
4. **参数回 GPU**：更新后的 fp16 shard 送回各自 GPU，一次 AllGather（$\approx\Psi$）拼回完整参数。GPU 间的梯度 AllReduce 就此消失，只剩这一次参数 AllGather；代价是每卡每步约 $2\Psi$ 的梯度要过 PCIe。

显存账（7B、8 卡）：GPU 每卡 fp16 参数 14 GB + bucket + 激活，CPU 每卡 $\approx 10.5$ GB 优化器状态 + 梯度缓冲——单张 32 GB 的卡配上[激活重计算](./practice.md)能跑 10B 模型，这是它的成名场景。

代价是两条窄路：PCIe 只有 HBM 带宽的几十分之一（7B 模型每步约 14 GB 梯度要过 PCIe，好在能藏进反向计算里）；CPU 的内存带宽与标量算力也远弱于 GPU，典型吞吐损失百分之几十。适合"显存卡死、吞吐可以将就"。

### ZeRO-Infinity：参数 shard 也下沉，直到 NVMe

万亿参数时连 ZeRO-3 的 $16\Psi/N$ 都放不下（1T、64 卡：每卡 250 GB），就把参数 shard 也放到 CPU DRAM，再不够下沉到 NVMe，显存里只留"正在算的那一层"的临时全量参数。关键不在放哪，而在**怎么喂**——带宽预算下的流水线预取：算第 l 层时，第 l+1 层的 shard 已经在 NVMe → CPU DRAM → PCIe → GPU 的三级流水上双缓冲地跑，让窄路全程满载；每级实测带宽多少，shard 就切多细（bandwidth-centric 分片调度）。激活则交回[激活重计算](./practice.md)。

| | GPU 每卡常驻 | CPU DRAM | NVMe |
| --- | --- | --- | --- |
| ZeRO-Offload | $2\Psi$ fp16 参数 + 激活 | $12\Psi/N$ 优化器状态 + 梯度缓冲 | — |
| ZeRO-Infinity | 激活 + 预取缓冲 | 参数 / 优化器 shard 暂存 | 三类状态的溢出层 |

效果定位：单卡数百亿、单机万亿级从"不可能"变成"能跑"，吞吐再降一到两个量级——"能跑"和"跑得快"从此是两件事。

### FSDP 的对应开关

PyTorch 里对应的开关是 FSDP 的 `CPUOffload(offload_params=True)`，思路与 ZeRO-Offload 相同，机制细节见 [PyTorch FSDP 与 FSDP2](./fsdp.md) 的配置一节。

## FSDP：PyTorch 原生的 ZeRO-3

FSDP（Fully Sharded Data Parallel，全分片数据并行）是 PyTorch 官方的分片数据并行，机制就是上一节的 ZeRO-3：按"wrap 单元"（通常是每层 decoder block）分片，前向逐单元 AllGather 参数、反向再 AllGather + ReduceScatter 梯度，通信语义与 ZeRO-3 完全一致，每步约 $3\Psi$。

PyTorch 侧的工程细节——FSDP1（包装器 + FlatParameter）与 FSDP2（`fully_shard` + DTensor）两代实现的机制拆解、关键配置、两代逐项对比与迁移建议——都在下一篇 [PyTorch FSDP 与 FSDP2](./fsdp.md)，这里不重复。

## 实践要点与坑

- **改并行别顺手改了大 batch**：扩容 DP 时若 $B_{\text{micro}}$、$k_{\text{accum}}$ 不变，global batch 会变成 N 倍，学习率和训练步数全歪。先锁 global batch，再分配三个乘数。
- **`no_sync()` 别漏**：梯度累积时忘记关同步，中间步白做 AllReduce。
- **`find_unused_parameters=True` 很慢**：每步都会遍历 autograd 图找未使用参数，能不用就不用。
- **ZeRO-3 / FSDP 的显存峰值不只是 $16\Psi/N$**：还有激活、临时 AllGather 的那一层参数、通信缓冲和显存碎片，估算时留 20%~30% 余量。
- **通信重叠决定实际吞吐**：bucket 太大占显存、太小通信碎片化；ZeRO-3 要开参数预取（prefetch / `limit_all_gathers`）才能不让 AllGather 串行化。
- **选型速查**：单机 ≤8 卡优先 DDP，装不下上 ZeRO-2/3 或 FSDP；多机几十到几百卡常见 FSDP / ZeRO-2/3 叠可选 TP=2/4；千卡级预训练则是 Megatron 系 TP+PP+DP(+ZeRO-1)，见[混合并行与工程实践](./practice.md)。

## 下一篇

ZeRO 切的是**显存冗余**，但每张卡仍然要完整算一遍每一层——计算没有并行。先把这套机制在 PyTorch 里的原生实现跑明白，见 [PyTorch FSDP 与 FSDP2](./fsdp.md)；然后才轮到把计算本身切开——[张量并行](./tensor-parallel.md)。
