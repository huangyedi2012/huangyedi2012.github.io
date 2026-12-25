---
sidebar_position: 4
title: 高效注意力算子：FlashAttention 与 Flash-Decoding
description: 注意力慢不在算而在搬数据——FlashAttention 用分块与 online softmax 不写出 n × n 矩阵、把显存降到线性并让 prefill 回到算力受限；PagedAttention 让算子直接读分页 KV；Flash-Decoding / Split-K 解决长上下文 decode 并行度不足；以及 SDPA、CUDA Graph、算子融合这些让 GPU 不空转的工程
keywords: [FlashAttention, FlashAttention-2, FlashAttention-3, Flash-Decoding, PagedAttention, SDPA, FlexAttention, online softmax, tiling, IO 感知, CUDA Graph, 算子融合, split-K, 注意力算子, kernel, SRAM, HBM]
---

# 高效注意力算子：FlashAttention 与 Flash-Decoding

:::note[前置]
[Transformer 架构](/llm-basics/transformer)——知道注意力在算什么（$QK^\top$ → softmax → 加权求和 $V$）、KV Cache 在缓存历史 token 的 K/V；[解码策略](/llm-inference/decoding)——decode 一步只出一个 token、本质是访存密集任务。系统侧（分页管理、前缀复用）是本栏目后续文章的事，本篇专注算子本身。
:::

注意力的 FLOPs 没变，FlashAttention 却能快好几倍——前提是想清楚一件事：**attention 的瓶颈不在算，在搬**。架构侧"少算注意力"（滑窗、稀疏、线性化）是另一条路，见 LLM 基础专题的《注意力的省法》（规划中）；本篇讲算子实现层——**数学结果一字不改，只改它怎么被算出来**。

## 真实瓶颈：n × n 矩阵的搬运账

GPU 的内存是分层的：

| 层级 | 容量（A100 量级） | 带宽 |
| --- | --- | --- |
| SRAM（每 SM 片上） | 192–256 KB，合计约 20 MB | 比 HBM 高一个数量级 |
| HBM（显存） | 40–80 GB | 1.6–2.0 TB/s（H100 3.35） |
| 主存（PCIe） | TB 级 | 十几 GB/s |

算力口径：H100 的 bf16 稠密算力近 1000 TFLOPS，除以 3.35 TB/s 的 HBM 带宽，**平均每个字节要摊约 300 次 FLOPs** 才算喂饱 Tensor Core。矩阵乘做得到——分块后中间结果驻留 SRAM、反复重用；朴素 attention 做不到——它的中间矩阵是 n × n，塞不进 SRAM，只能写回 HBM 再读回来。

朴素实现的流程：算出 $S = QK^\top$ **写回 HBM** → 读回来逐行 softmax 得 $P$，**再写回** → 再读回来算 $O = PV$。中间矩阵进出 HBM 四次。量化一下（batch 1、4K 上下文、32 头、fp16）：$S$、$P$ 各约 **1 GB**，一层 attention 光中间矩阵就有 ~4 GB 的 HBM 流量，80 层模型一次 prefill 要搬 300+ GB——按 2 TB/s 光搬运就得上百毫秒，而计算本身只要几十毫秒。这就是 memory-bound：**算力闲着，等显存。**

## FlashAttention：分块，让中间矩阵只活在 SRAM 里

FlashAttention 的做法是把三层循环重新排布：

- **外层按 Q 分块**（每块 $B_r$ 行）：一块 $Q_i$ 连同累加器一起搬进 SRAM；
- **内层按 K / V 分块**（每块 $B_c$ 行）：每次搬进一小块 $K_j, V_j$，现算 $S_{ij} = Q_i K_j^\top$（$B_r \times B_c$，够小）、现做 softmax 的一部分、乘上 $V_j$ 累加；
- **内层扫完全部 K/V 块**，这块 Q 的输出 $O_i$ 才写回 HBM，换下一块 Q。

于是任何时刻 HBM 上只有 Q、K、V、O 这些 $O(n \cdot d)$ 的张量，**n × n 的 S 和 P 从头到尾不存在**——显存从 $O(n^2)$ 降到 $O(n)$，128K 上下文"中间矩阵放不下"的问题直接消失。这就是论文标题里的 IO-awareness：算法设计围绕内存层级展开，FLOPs 一条没省，省的全是搬运。

![FlashAttention 与朴素实现的对照：朴素实现把 S、P 两个 n × n 矩阵写回 HBM 再读回；FlashAttention 在 SRAM 里分块现算，用 online softmax 维护运行统计量，全程只有 Q/K/V/O 进出显存](/img/flash-attention-tiling.svg)

三个要点：

- **Exact attention**：结果与朴素实现一致（浮点求和顺序不同，差在数值噪声内）。它和滑窗、稀疏、线性注意力不是一路——后者改数学，它只改 IO；
- **反向同样分块**：前向为每行留下统计量 $(m, l)$（各 $O(n)$），反向不读 S、P，用统计量现算重建。训练侧省下的 n × n 显存直接换成更长的序列或更大的 batch；
- **账本**：访存量从 Θ(n² + nd) 降到 $O(n^2 d^2 / M)$（M = SRAM 大小）。论文口径：4K 序列上 kernel 本体比 PyTorch 朴素实现最高快 7.6 倍，端到端 BERT-large 快 15%、GPT-2 快约 3 倍。

## Online softmax：一边流式读，一边算 softmax

分块的拦路虎是 softmax：它对**整行**求 max 和归一化分母，而分块后每次只见到一小段。online softmax 的解法是维护**运行统计量**，来了新块就增量更新——设当前块的分数为 $s$：

$$
m^{\text{new}} = \max(m^{\text{old}},\ \max s), \qquad
l^{\text{new}} = e^{m^{\text{old}} - m^{\text{new}}}\, l^{\text{old}} + \sum_t e^{s_t - m^{\text{new}}}
$$

$$
\tilde O^{\text{new}} = e^{m^{\text{old}} - m^{\text{new}}}\, \tilde O^{\text{old}} + \sum_t e^{s_t - m^{\text{new}}}\, v_t, \qquad
O_i = \tilde O^{\text{final}} / l^{\text{final}}
$$

$\tilde O$ 是**未归一化**的输出累加器：新块的 max 更大时，把已积累的结果按 $e^{m^{\text{old}} - m^{\text{new}}}$ 重缩放，再把新块的贡献加进来；全部块扫完后除以 $l$ 一次归一化。本质是**用每次迭代多出的一次 rescale 乘法，换掉 n × n 矩阵的落盘**——这笔交换稳赚。

顺带解决两个问题：

- **数值稳定**：减 max 本来就是 softmax 的标配（fp16 里 $e^{11} \approx 6$ 万，直逼 65504 的表示上限，attention 分数乘完 $1/\sqrt{d_k}$ 仍可能越线），online 版把这一步融进了流式更新；
- **causal mask 的免费红利**：分块后大量 Q/K 块对整体落在掩码外（下三角之外），这些块**不用加载、不用算**，直接跳过——分块白送约一半的块。

记住这个"对齐 max → rescale → 求和"的合并式，它还会在两处再现：Flash-Decoding 的归并（下文）和 Ring Attention 的跨卡归并（[张量并行](/llm-training/distributed-training/tensor-parallel)的 CP 一节用的是 FlashAttention 同款在线 softmax）。

## 在 PyTorch 里用上它：SDPA

工程上你几乎不需要直接调 flash-attn 库——PyTorch 2.x 把这些 kernel 内置成了 SDPA（scaled dot-product attention），一行调用：

```python
from torch.nn.functional import scaled_dot_product_attention as sdpa

O = sdpa(Q, K, V, is_causal=True)  # 自动挑 flash / efficient / cuDNN / math 后端
```

PyTorch 会按形状、dtype、硬件在几个后端里挑：**flash**（FA2 内核）、**efficient**（xformers/CUTLASS 的 memory-efficient attention）、**cuDNN**（新硬件）、**math**（朴素公式兜底）。两个工程上的坑：

- **挑不中会静默回退**——不报错，但悄悄变慢。约束例如 flash 后端 head dim ≤ 256：Gemma 4 的 global 层 head dim 是 512，SDPA 只能落到 memory-efficient，长请求时占掉一半 GPU 时间（见 [Gemma 4 31B](/models/gemma-4-31b)）；
- **插在 logits 与 softmax 之间的操作只有 math 后端能做**：Gemma 2 的 logit softcap 就卡在这里，社区 serving 一度只能回退 eager（见 [Gemma 2 与 Gemini 1.5](/models/google/gemma2-gemini15)）。

排查姿势：用 `torch.nn.attention.sdpa_kernel([...])` 显式锁后端，对比各后端耗时，先确认"到底在跑哪个"再谈优化。介于 SDPA 和自写 kernel 之间还有一档 **FlexAttention**：用 `score_mod` / `mask_mod` 描述对分数的改动（滑窗、ALiBi、softcap 都能表达），`torch.compile` 编出一个 fused kernel——改动不大时先试它。

## FlashAttention-2：把利用率提上来

FA1 留了三处不满：

- **非矩阵乘 FLOPs 占比高**：softmax、rescale、mask 不走 Tensor Core（吞吐只有几分之一），占掉太多时间；
- **并行度不够**：线程块只开到 batch × 头数——长序列（batch 小）配 GQA/MQA（头少）时，块数喂不饱上百个 SM；
- **causal 布局浪费**：内外循环照搬完整矩阵的遍历，上三角的块白算后丢弃。

FA2 的三件事：

1. **并行度扩到序列维**：batch × 头数 × **Q 块数**，每 SM 领一段 Q、内层扫全部 K/V——GQA 和长序列不再让 GPU 空转；
2. **压非矩阵乘 FLOPs**、重新划分 warp 对矩阵乘的分工，让 Tensor Core 的占用率上去；
3. **反向换向**：沿 K/V 块并行、内层扫 Q，配合前向留下的统计量。

效果：比 FA1 快约 2 倍，前向最高跑到 A100 矩阵乘峰值的 ~73%（论文口径）——"数学不变的 exact attention"基本触到当时硬件的上限。后续的 FA3（Hopper：TMA 异步搬运 + warp specialization + FP8）与 FA4（面向更新的硬件）延续同一条主线：**谁更会喂 Tensor Core、谁能把搬数藏进算数里**。站内 Karpo-Decision-31B 的实测就用过 FA4 的 varlen kernel（见 [Karpo-Decision-31B](/jev/open-source/karpo-decision-31b)）。

## PagedAttention：算子读分页 KV

前面默认 KV 是一整块连续张量。vLLM 把这个假设拆了：KV cache 按**固定块大小**（默认 16 token）散在显存池里，逻辑上连续、物理上靠块表（block table）映射。整块预留式分配的显存碎片/浪费可达六成以上，分页压到 4% 以内，还顺带支持零拷贝的前缀共享。

算子这边要配合改：attention kernel 不再假设 K/V 连续，**接受块表参数、逐块 gather**。flash-attn 2 之后原生支持 paged KV，vLLM 的推理路径就是这条组合。

代价与收益都算得清：一次间接寻址 + 不完全连续的访存，gather 比连续布局慢一成上下；换来的是显存利用率与并发上限的大幅提升——服务场景净赚。更重要的是观念变化：**算子不再是纯数学对象，它得和系统的内存管理协同设计。**

## Decode 的并行：Flash-Decoding / Split-K

decode 一步，每个头只有**一行** query（1 个新 token），要对全部历史 KV 做 softmax 加权。按 Q 分块的 FA2 在这里失效：并行度 = batch × 头数，往往就几十个线程块，每块还要**串行**扫完 10 万 token 的 KV——GPU 几千个核大半闲着，一步 attention 的时间随上下文线性增长。

Flash-Decoding 的解法借自 GEMM 的 split-K：**沿 KV 维切开**。把 10 万 token 的 KV 切成 N 段，N 个线程块并行各算一段，各自产出部分和 $(\tilde O_i, m_i, l_i)$；最后一个轻量 **combine kernel** 做归并——还是那个 online softmax 合并式：

$$
m = \max_i m_i,\qquad
\tilde O = \sum_i e^{m_i - m}\, \tilde O_i,\qquad
l = \sum_i e^{m_i - m}\, l_i,\qquad
O = \tilde O / l
$$

并行度从几十变几十 × N，一步 attention 从 ∝ T 变成 ∝ T/N + 归并。

![Flash-Decoding：把长上下文 KV 沿序列切成 N 段并行计算，各块产出未归一化部分和与统计量，combine kernel 对齐 max、rescale、求和得到完整输出](/img/flash-decoding-splitk.svg)

什么时候值得开：**长上下文、batch 小**的 decode——SM 空得越狠收益越大；batch 大时 SM 本来就满，切段只多出归并开销。prefill 和 decode 的策略就此分叉：**prefill 按 Q 分块（算力受限，要利用率），decode 沿 KV 切段（带宽受限，要并行度）**——同一个数学，两种并行。

## 让 GPU 不空转：CUDA Graph 与算子融合

decode 一步的调用结构是：~80 层 × 每层十来个小 kernel（norm、QKV、attention、输出投影、FFN）+ 采样，单个 kernel 只有几微秒到几十微秒，而每次 kernel launch 本身就要几微秒、加上 CPU 调度——**GPU 一半时间在等下一个 kernel**。

- **CUDA Graph**：把整个 decode step 捕获成一张图，之后每步一次 replay，CPU 参与压到最低。vLLM 默认开启（`enforce_eager=True` 是关掉它的退路）。代价是 shape 要固定：batch 和上下文长度变了得重新捕获或 padding——动态性换吞吐；
- **算子融合**：RMSNorm + QKV 投影这类相邻小算子合成一个 kernel（`torch.compile` 或引擎手写 op），少一次显存往返、少一次 launch；
- **量化矩阵-向量乘**：decode 是带宽受限，每步都要读全部权重——W4A16 的 GEMV kernel 让要搬的字节直接除以 4，省的就是 decode 最贵的那条路。

一句话总结：**prefill 拼算力利用率，decode 拼搬运效率**——两个阶段的瓶颈不同，别拿同一套指标套到底。

## 什么时候值得自己写 kernel

自写是最后手段，按这个顺序排查：

1. **profile 先行**：确认瓶颈真是 attention（常见的误会：瓶颈在采样、网络或 CPU 调度）；
2. **确认现成后端真的没吃上**：锁 SDPA 后端对比、查形状约束（head dim、dtype、序列长）；
3. **三类"现成不支持"的信号**：head dim 超限（Gemma 4 的 512 > FlashAttention 的 256）；特殊结构插在 logits 与 softmax 之间（softcap）；新硬件没有适配（如 sm_120 上没有 head dim 512 的现成 kernel）；
4. **有实测收益再动手**：站内实例——RTX PRO 6000 上自写 Triton global attention，前向提速 1.8–2×，32K 请求从 10.4 s 降到 8.0 s，输出差异只在 bf16 噪声级（见 [Karpo-Decision-31B](/jev/open-source/karpo-decision-31b)）；
5. **写法上先 Triton 后 CUDA**：Triton 不用管寄存器分配与调度细节，跨卡架构可移植；写完必须与 math 后端对拍数值、测三档长度、留退化路径。

最后提醒：kernel 是**跟硬件绑定的资产**——flash-attn 的大版本升级、显卡换代都可能让它过时，维护成本要提前计入。

## 小结

| 手段 | 解决什么 | 边界 |
| --- | --- | --- |
| FlashAttention：分块 + online softmax | n × n 不落盘：显存 $O(n)$，prefill 回到算力受限 | 数学不变；有 head dim ≤ 256 等形状约束 |
| FlashAttention-2 / 3 | 利用率：并行度扩到序列维、压非矩阵乘 FLOPs | decode 并行度依然不够 → 下一行 |
| Flash-Decoding / split-K | 长上下文 decode 喂饱 GPU | batch 大时不必开；归并有额外开销 |
| PagedAttention | 算子读分页 KV：碎片归零、前缀共享 | gather 有约一成的吞吐开销 |
| CUDA Graph + 算子融合 + 量化 GEMV | 消灭 launch 开销，decode 拼搬运 | shape 动态时要重新捕获 |

而所有这些共享同一个核心机制——**online softmax 的"对齐 max → rescale → 求和"合并式**：FlashAttention 的块间累积、Flash-Decoding 的并行归并、Ring Attention 的跨卡归并，用的都是它。学会一次，处处受用。

## 参考材料

- Dao et al., 2022, FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
- Dao, 2023, FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
- Shah, 2023, Flash-Decoding for long-context inference（博客）
- Kwon et al., 2023, Efficient Memory Management for Large Language Model Serving with PagedAttention（vLLM, SOSP）
- PyTorch 文档：scaled_dot_product_attention 与后端选择、FlexAttention、CUDA Graphs
- 站内：[Transformer 架构](/llm-basics/transformer) · [解码策略](/llm-inference/decoding) · [张量并行（CP / Ring Attention）](/llm-training/distributed-training/tensor-parallel) · [Gemma 4 31B](/models/gemma-4-31b) · [Karpo-Decision-31B](/jev/open-source/karpo-decision-31b)
