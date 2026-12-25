---
sidebar_position: 5
title: 张量并行
description: Megatron 式张量并行（TP）怎么把同一层矩阵切到多卡——列并行/行并行配对、Attention 多头切分、每层 2 次 AllReduce 的通信账、为什么 TP 必须留在 NVLink 域内，以及序列并行 SP 与上下文并行 CP
keywords: [张量并行, TP, Megatron-LM, 列并行, 行并行, AllReduce, 序列并行, SP, 上下文并行, CP, Ring Attention]
---

# 张量并行：把一层矩阵切到多卡上

:::note[前置]
[Transformer 架构](/llm-basics/transformer) 的 decoder block（注意力 + FFN），以及[综述](./overview.md)里的 AllReduce。上一篇：[PyTorch FSDP 与 FSDP2](./fsdp.md)。
:::

ZeRO 把重复的显存切掉了，但每张卡仍然要**完整地算一遍每一层**。如果你想要的是一层 FFN 的矩阵乘法由 8 张卡一起算——显存和计算都按 1/8 分——那就是张量并行（Tensor Parallelism, TP）。这一篇拆 Megatron-LM 的经典做法：只加少量 AllReduce，就能把每一层的矩阵切得干干净净。

## 一个线性层，两种切法

线性层算的是 $Y = XW$。以 $W$ 的形状 $h \times h'$ 为例（FFN 里第一个矩阵是 $h \times 4h$），要分到 N 张卡上，只有两个自然的切法。

### 列并行（Column Parallel）

把 $W$ 按**列**切成 N 份，每张卡拿一份，输入 $X$ 每张卡都有（复制）：

$$
Y = XW = X\begin{bmatrix} W_1 & W_2 & \cdots & W_N \end{bmatrix} = \begin{bmatrix} XW_1 & XW_2 & \cdots & XW_N \end{bmatrix}
$$

每张卡算出 $Y$ 的一段列，输出按列分片。**前向不需要任何通信**——代价是下一层必须能接住一份分片的输入。

### 行并行（Row Parallel）

把 $W$ 按**行**切成 N 份，输入也按对应维度切成 N 份，每张卡用自己那段输入乘自己那段权重，算出一个**部分和**：

$$
Y = XW = \begin{bmatrix} X_1 & X_2 & \cdots & X_N \end{bmatrix} \begin{bmatrix} W_1 \\ W_2 \\ \vdots \\ W_N \end{bmatrix} = \sum_{i=1}^{N} X_i W_i
$$

最后做一次 **AllReduce 求和**，每张卡才得到完整的 $Y$。前向 1 次 AllReduce，反向 1 次。

## 配对：整个 MLP 只通信一次

秘诀是让两种切法首尾相连。FFN 是"线性 → 激活 → 线性"：

$$
Y = \mathrm{GeLU}(XW_1)\,W_2
$$

- 第一层 $W_1$ 用**列并行**：每卡得到一段列，激活函数 GeLU 是逐元素的，本地照算；
- 第二层 $W_2$ 用**行并行**：它的输入正好是上一步列并行的分片输出，直接乘、得部分和；
- 最后 1 次 AllReduce 把所有部分和加成一个完整的 $Y$。

整个 FFN 前向**只同步一次**，反向也只需一次（给列并行层归约输入梯度）。

![Megatron 张量并行 MLP：X 复制到 GPU0/GPU1，W1 按列切、GeLU 逐元素、W2 按行切得两份部分和，一次 AllReduce 求和得到完整 Y](/img/megatron-tp-mlp.svg)

### Attention 怎么切

Attention 不像 FFN 那样天然是"两个线性层夹一个逐元素函数"，但多头结构本身就是沿头维组织的——每个头独立做注意力，头与头之间直到拼接前没有数据依赖：

$$
\text{head}_i = \mathrm{softmax}\!\left(\frac{Q_iK_i^\top}{\sqrt{d_k}}\right)V_i, \qquad Y = \mathrm{Concat}(\text{head}_1, \cdots, \text{head}_h)\,W_O
$$

softmax 是在**序列维**上做的（TP 不切序列，每卡有完整序列），所以按头切开之后，每个头就是一台独立的小型注意力机器。整个注意力块这样搭配：

- **QKV 投影：列并行**。Q、K、V 三块权重本可分开存，实践中通常 **fused**（拼接）成一块 $h \times 3h$ 的大矩阵（Q、K、V 各占 $h$ 列）、一次矩阵乘算完——结果等价且更快，TP 按列切一刀也正好每卡拿到自己那 $h/N$ 个头对应的三段列。输入 $X$ 复制，前向零通信；
- **每卡本地算完自己的头**：注意力分数、softmax、对 $V$ 加权求和全在本地完成。这一步零通信的原因和 GeLU 一样朴素：各头互不依赖，头维上相当于做了一次"数据并行"；
- **输出投影 $W_O$：行并行**。$W_O$ 形状 $h \times h$，按行切；各卡手里那几个头的输出按头序排好，正好是完整拼接输出 $O$ 的第 $i$ 段列——恰好就是行并行要求的"输入按行分片"，和 MLP 里 GeLU 输出衔接 $W_2$ 的位置一一对应；
- 1 次 AllReduce 把 N 份部分和加成完整输出，前向 1 次、反向 1 次——下一节账本里每层前向 2 次 AllReduce 的第一笔就来自这里。

参数量严格除以 N：每卡存 $W_{QKV}$ 的 $h \times 3h/N$ 和 $W_O$ 的 $h/N \times h$。

![Megatron 张量并行 Attention：X 复制到 GPU0/GPU1，QKV 投影按头切列（每卡一半的头），各头独立算 attention 零通信，输出投影按行切得两份部分和，一次 AllReduce 求和得到完整 Y](/img/megatron-tp-attention.svg)

#### GQA：KV 头不够分就复制

现代模型的 KV 头远少于 Q 头（Llama 3 70B：64 个 Q 头、8 个 KV 头）。Q 头按 TP 均分没问题，KV 头不够分就只能复制：TP=8 时每卡分到 8 个 Q 头、1 个 KV 头，正好；TP=16 就得每 2 张卡共享同一份 KV——KV 显存不再随 TP 下降，通信也白增多。所以 **TP 度受 KV 头数约束**（MQA 只剩 1 个 KV 头，KV 在所有 TP 卡上完整复制）。

两个实现细节：Megatron 训练侧要求 Q 头数和 KV 头数都能被 TP 整除；推理引擎（如 vLLM）则允许 TP 超过 KV 头数，靠复制 KV 硬上。另外加载 HF 权重时要做一次重排——HF 里 Q、K、V 是独立矩阵，Megatron 的 fused 布局要求每张卡的连续分片正好装下自己那几个头，得按 KV group 把权重重新排布。

## 通信账本：每层 2 次 AllReduce

每个 transformer 层前向 2 次 AllReduce（attention 输出投影后 1 次、FFN 后 1 次），反向也是 2 次；每次的通信量是 $b \cdot s \cdot h$ 个元素（micro-batch、序列长、hidden 维）：

$$
V_{\text{TP}}^{\text{前向}} = 2 \times (2\,b\,s\,h)\ \text{字节}
$$

和计算量比：每层计算量 $\propto b\,s\,h^2$，通信量 $\propto b\,s\,h$，**通信/计算比 $\propto 1/h$**——hidden 越宽 TP 越划算。但通信发生在**每一层**，单次消息小、延迟敏感。

### 为什么 TP 留在节点内

| 互联 | 带宽 | 用途 |
| --- | --- | --- |
| NVLink（节点内，H100 SXM） | 双向 900 GB/s | TP |
| InfiniBand 400 Gb/s（跨节点） | 约 50 GB/s | PP / DP / EP |

差近 20 倍。经验法则：**TP 度 ≤ 单节点 GPU 数（通常 8）**；除非机器有更大的 NVLink 域（如 GB200 NVL72 这类机柜级互联），否则不要跨节点做 TP。

还有两点反直觉：

- **TP 不是越大越好**：每卡计算量 $\propto 1/\text{TP}$，通信占比随之上升；TP=16 往往比 TP=8 慢；
- **小 batch 推理更要小心**：batch 小时计算填不满，AllReduce 延迟成了主导，TP 多了反而更慢。
- 常见取值 TP = 2 / 4 / 8，且**总是和 DP 组合**：一个 TP 组的 N 张卡算同一份数据、每卡只算 1/N 的矩阵，TP 组之间做数据并行。

## 进阶：序列并行 SP 与上下文并行 CP

TP 把权重和矩阵乘切干净了，但沿序列维还埋着两笔账：**激活里的重复劳动**（SP 解决）和 **attention 自己随 $s$ 增长的账单**（CP 解决）。两者都切序列，但切的位置完全不同。

### 序列并行（SP，Megatron 版）

TP 有一处浪费：LayerNorm、dropout、残差这些**逐 token 操作**没有权重矩阵可切，TP 下每张卡都对**完整序列**重复算、重复存——$(s, h)$ 的激活在一层里出现好几次，全是冗余。

Megatron 的做法：把这些算子所在的区域沿**序列维**切成 TP 份，每卡只持 $s/N$ 个 token 的激活（$(s, h) \to (s/N, h)$）。和 TP 衔接靠两个集体通信换向：

- **进矩阵区前 AllGather**：把序列分片拼回完整的 $(s, h)$，各卡才有全部 token 去算自己那几个头的矩阵乘；
- **行并行出来后 ReduceScatter**（顶替原地的 AllReduce）：把部分和**边归约边按序列切开**，各卡拿回自己的 $(s/N, h)$ 分片，回到 SP 区域接着算 LN / 残差 / dropout；
- AllReduce 本来就等价于 ReduceScatter + AllGather，所以**总通信字节数一分不涨**，逐 token 区域的激活显存直接 ÷ TP。反向同样镜像一遍。

注意：SP 度就是 TP 度（同一个组、同一个 N）；它省的是**非矩阵区域**，矩阵区域的激活靠 TP 自身的切分加重算。另外别和 DeepSpeed 文档里的 "sequence parallelism" 混淆——那说的是 Ulysses（见下），不是这个。长序列训练基本必开：通信零开销，纯赚显存。

### 上下文并行（CP）/ Ring Attention

SP 再省，attention 自己的账单还随 $s$ 飞涨：计算 $O(s^2)$、KV 激活 $\propto s$，128K 长度下单卡放不下也算不动。CP 干脆把**序列本身**再切 CP 份：每卡只持 $s/\text{CP}$ 个 token 的 Q/K/V，注意力由 CP 组协作完成。

Ring Attention 的机制：

- 每卡先拿**本地 KV** 算本地 Q；然后把 K/V **沿环轮转**——每步把手里的 KV 发给下家、收上家的，转 CP−1 步后每张卡见过了全部 KV；
- softmax 要对**全部 key** 求 max 和归一化分母，但每步只见一段——用**在线 softmax**（FlashAttention 同款）：维护运行中的 max 和分母，新段落进来先更新统计量、必要时重缩放已积累的结果，最后统一归一化；
- 环上点对点通信与分块矩阵乘**重叠**进行，P2P 延迟藏进计算里。

账本：注意力计算、KV 激活 ÷ CP；通信是每卡轮转自己的 KV，总量约 $2\,b\,s\,h \times \frac{\text{CP}-1}{\text{CP}}$，点对点、可被计算掩盖——所以 CP 对互联的要求远低于 TP（后者是每层都来的同步 AllReduce），**可以跨节点开**。因果 mask 还有个坑：越靠后的 token 要看的 key 越多，朴素环分配负载不均，实际用 zigzag / 均衡切分解决（每卡拿两段不连续的 token）。

两条流派：

- **Ring**（如上）：纯 P2P，对头数没有要求，GQA 友好；
- **DeepSpeed-Ulysses**：每卡持 $s/\text{CP}$ 序列 × 全部头，进 attention 前 **AllToAll** 转成"完整序列 × $h/\text{CP}$ 个头"（等于在头维做 TP 式切分），算完再 AllToAll 回来。用的是优化好的 AllToAll 原语，但**头数要能被 CP 整除**——GQA 的约束又回来了，跨节点 all-to-all 也更容易拥塞。

Megatron 里 CP 通常和 SP 一起开：SP 区域的序列切分倍数变成 **TP × CP**。Llama 3 的 128K 长上下文阶段就是在 TP / PP / DP 之上叠了 CP（所谓 4D 并行）。

| | 序列并行 SP | 上下文并行 CP |
| --- | --- | --- |
| 切的位置 | 非矩阵区域（LN / dropout / 残差） | 注意力核心（Q/K/V 沿序列切） |
| 序列切分倍数 | TP | CP（叠加后 SP 区域按 TP×CP 切） |
| 通信 | AllGather + ReduceScatter，字节不变 | 环上 P2P 轮转 KV，可被计算掩盖 |
| 解决什么 | 逐 token 激活的冗余显存 | $O(s^2)$ 计算 + KV 显存 ÷ CP |
| 什么时候开 | 长序列训练基本必开 | 128K+ 超长上下文 |

## 小结

- **列并行**：输出切列，前向不通信；**行并行**：输入切行，前向 1 次 AllReduce（求和）；
- 配对后每层**前向 2 次 AllReduce、反向 2 次**，每次 $b\,s\,h$；
- 通信/计算比 $\propto 1/h$，延迟敏感 → **待在 NVLink 节点内，TP ≤ 8**；
- 长序列再叠 **SP / CP**。

下一篇：[流水线并行](./pipeline-parallel.md)——切完层内，再切层间。
