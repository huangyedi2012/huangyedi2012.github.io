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

### 序列并行（SP，Megatron 版）

TP 有一处浪费：LayerNorm、dropout、残差这些**逐 token 操作**在每张卡上重复算、重复存（每卡都要一份完整序列的激活）。Megatron 的序列并行把这些区域沿序列维切成 TP 份，省下这部分激活；同时把行并行前的 AllReduce 换成 ReduceScatter + AllGather（字节数不变），激活显存再除以 TP。长序列训练基本必开。

### 上下文并行（CP）/ Ring Attention

序列再长到 128K 以上，需要把序列本身分给多张卡：每张卡持一段 Q/K/V，KV 沿环轮转，用在线 softmax 把各段算出的部分注意力合起来——Ring Attention / FlashAttention 变体。Attention 的 $O(s^2)$ 计算按 CP 切分，显存按 $1/\text{CP}$ 降；通信是环上点对点、量级与序列长成正比（DeepSpeed-Ulysses 则用 AllToAll 在"序列切分"和"头切分"两种布局间转换）。Llama 3 训练 128K 长上下文阶段就是在 3D 并行上叠了 CP。

## 小结

- **列并行**：输出切列，前向不通信；**行并行**：输入切行，前向 1 次 AllReduce（求和）；
- 配对后每层**前向 2 次 AllReduce、反向 2 次**，每次 $b\,s\,h$；
- 通信/计算比 $\propto 1/h$，延迟敏感 → **待在 NVLink 节点内，TP ≤ 8**；
- 长序列再叠 **SP / CP**。

下一篇：[流水线并行](./pipeline-parallel.md)——切完层内，再切层间。
