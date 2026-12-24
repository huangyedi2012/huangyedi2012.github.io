---
sidebar_position: 2
title: 位置编码与 RoPE
description: 注意力为什么对顺序无感、位置编码三代方案的演化（sinusoidal → learned absolute → RoPE），RoPE 的旋转机制与频率频谱，p-RoPE 只旋转部分维度的取舍，以及 PI / NTK-aware / YaRN 缩放外推如何支撑 8K→128K→1M 的上下文之战
keywords: [RoPE, 旋转位置编码, p-RoPE, partial RoPE, 位置编码, rotary embedding, 频率频谱, 位置插值, NTK-aware, YaRN, 上下文外推, ALiBi]
---

# 位置编码与 RoPE

:::note[这篇文章的位置]
前置：[Transformer 架构](/llm-basics/transformer)。读完这篇，你应该能看懂 RoPE、base（θ）、p-RoPE / partial、位置插值、YaRN 这一组词——并且看懂 [Gemma 4 篇](/models/gemma-4-31b)架构图里"RoPE partial 0.25 / θ=1e6"这类标注在说什么。
:::

## 为什么需要位置编码

自注意力对顺序**完全无感**：Q·K 点积是逐 token 对的集合运算，把输入序列打乱，每个 token 算出的内容不变（只是换了位置）。"第 3 个词是主语、第 7 个词是动词"这类顺序信息，注意力结构本身一概不知道——**必须从外面注入**。

注入有两条路线，决定了后面所有的演化分岔：

- **加在输入端**：把位置信息直接加进 embedding（绝对编码路线）；
- **加在注意力内部**：在 Q/K 点积之前对向量做与位置相关的变换（RoPE 路线）。

## 三代方案

| 方案 | 做法 | 问题 |
| --- | --- | --- |
| sinusoidal（2017 原版） | 固定三角函数叠加，不训练 | 训练长度之外质量骤降 |
| learned absolute（GPT-2/3） | 给每个位置学一个向量，简单有效 | **上下文锁死**：训练 2,048 就只有 2,048 个向量，没有第 2,049 个 |
| **RoPE**（RoFormer 2021 提出，LLaMA 2023 定型） | 旋转 Q/K，天然相对位置 | 几乎没有——且可缩放（下文） |

绝对编码的问题在 [GPT-3 篇](/models/openai/gpt3-incontext)里被记为"留给后人最明显的改造点"，解封它的就是 RoPE。

## RoPE 机制：一组不同转速的时钟

把注意力头的维度两两配对（d 维 → d/2 组），每组看成一个 2D 平面。token 在位置 m，第 i 组平面就旋转角度 m·θᵢ：

$$
q_m^{(i)} = R(m\theta_i)\, q^{(i)}, \qquad \text{其中 } \theta_i = \text{base}^{-2i/d}
$$

频率档位直接从公式里来：i = 0 时 θ = 1——每前进一个 token 转一大步，**高频**，负责分辨近处的先后；i 越大 θ 越小——转得极慢，**低频**，负责分辨远处的相对位置。像三根指针：**秒针（高频）告诉你相邻事件谁先谁后，时针（低频）告诉你隔了几万 token**。

两个立刻能推出的性质：

1. **相对位置性质**：位置 m 的 Q 与位置 n 的 K 做点积时，两组旋转的差是 (m−n)·θᵢ——绝对位置 m、n 消失，只剩相对位移。模型学到的"相隔 k 个 token 该怎么关联"可以直接泛化到任何起点；
2. **可缩放**：整套系统就是一组时钟，改"转速表"（θ，即 base）或"读数"（m）都不碰架构——外推与插值由此成为可能。

**base 的含义**：θ 的下限是 1/base，所以 base（常见 10⁴ 或 10⁶）决定了"最慢的指针有多慢"——base 越大，低频端越慢，模型能精确度量的距离越长。这也是 [Gemma 4](/models/gemma-4-31b) 里 global 层 θ=1e6、滑窗层 θ=10⁴ 的差别：**管远距离的层配慢针，管局部的层快针就够**。

## p-RoPE：只旋转一部分维度

RoPE 默认旋转全部维度（p = 1）。**p-RoPE（partial RoPE）只旋转前 p 比例的维度对，其余维度原样通过**——未旋转维度在点积里退化为纯内容匹配，不带任何位置信息。

三个理由让"少转一点"常成为更好的选择：

1. **内容维是稀缺的**：低频维本来就转得极慢、近似没转，索性明着留出来做纯内容匹配——语义相似度完全不被位置噪声干扰；
2. **消融上不掉点**：GPT-NeoX 系把它做成可配参数（rotary_pct，20B 设 0.25），PaLM、Phi 等各取 0.25–0.5；多数实验里 p < 1 与 p = 1 质量相当甚至更好；
3. **与缩放正交**：后文的插值/缩放只需要作用于被旋转的维度，未旋转维度完全不受影响——p-RoPE 是外推工程里最省心的搭配。

**站内在用的例子**：[Gemma 4](/models/gemma-4-31b) 的 global 层就是 **RoPE partial 0.25 + θ=1e6**——head dim 512 里只有 25% 参与旋转，其余留给纯内容匹配，慢针集中在一小撮低频维上精确标定长距离；滑窗层只看 1,024 窗口，全量旋转 + 快针（θ=10⁴）足够。以后在架构图上看到"partial 0.25"，指的就是这个。

## 缩放与外推：上下文之战的引擎

RoPE 解决了"顺序怎么注入"，但**训练长度之外**，低频指针转过的角度模型没见过，质量会崩。三代修法全都不改架构、只动时钟：

| 方法 | 动什么 | 一句话 |
| --- | --- | --- |
| 位置插值（PI，2023） | 读数：m 压缩为 m·(L_train/L_target) | 所有指针同倍率放慢，需少量继续训练 |
| NTK-aware（2023） | 转速表：调大 base | 高频针不动、低频针放慢，免训练可外推一段 |
| **YaRN**（2023） | 按频率分档缩放 + 温度修正 | 高频少动、低频多动，目前主流 |

这场工程的战绩就是上下文之战本身：Llama 3 的 8K→128K（见 [LLaMA 篇](/models/meta/llama)）、Gemini 1.5 开启的 1M（见 [Google 演进路径](/models/google)）、[Gemma 4](/models/gemma-4-31b) 默认 32k 外推至 256k——**拼的从来不是注意力结构，而是这套时钟的缩放工程**。

## ALiBi：没赢的对照组

谱系里还有一条支线：ALiBi 干脆不做位置编码，直接在 attention 分数上按距离加线性惩罚（越远扣得越多）。外推简单、实现便宜，BLOOM、MPT 用过；但精确的相对位置信息被距离偏置抹掉，主流最终收敛到 RoPE 系。知道它存在，读老模型卡片时不至于卡住。

## 名词速查

| 词 | 一句话 |
| --- | --- |
| RoPE | 位置信息以 2D 旋转注入 Q/K，内积只依赖相对距离 |
| base / θ | 决定"最慢指针有多慢"——base 越大，可精确度量的距离越长 |
| p-RoPE / partial | 只旋转前 p% 维度，其余维度做纯内容匹配 |
| PI / NTK-aware / YaRN | 三代缩放工程：同倍率放慢 → 调大 base → 按频率分档 |
| ALiBi | 无位置编码、按距离线性惩罚的支线 |

## 延伸阅读

- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)（2021）——RoPE 原始论文
- Chen et al., [Extending Context Window via Position Interpolation](https://arxiv.org/abs/2306.15595)（2023）
- Peng et al., [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)（2023）
- 站内进阶：[Transformer 架构](/llm-basics/transformer) · [LLaMA 系列架构](/models/meta/llama) · [Gemma 4 31B](/models/gemma-4-31b)
