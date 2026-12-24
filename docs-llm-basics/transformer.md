---
sidebar_position: 1
title: Transformer 架构
description: LLM 的基石——decoder-only Transformer 从零拆解：注意力、FFN、残差与归一化（Post-LN → Pre-Norm → RMSNorm → QK-Norm）、位置编码，以及现代模型在这副骨架上改了什么
keywords: [Transformer, self-attention, decoder-only, Multi-Head Attention, FFN, RMSNorm, Pre-Norm, LayerNorm, QK-Norm, RoPE, 残差连接, KV cache]
---

# Transformer 架构

:::note[这篇文章的位置]
基础系列的目标是把你抬到能读懂[基座模型架构解读](/models/)的水平。读完这篇，你应该能看懂"decoder-only、Pre-Norm、RMSNorm、RoPE、GQA"这些词，并且知道**每个零件当初是为了解决什么问题才出现的**。
:::

Transformer 是几乎所有现代 LLM 的骨架，2017 年为机器翻译而生，2020 年起被 GPT-3 证明"只堆规模就能出能力"——此后六年全行业的架构论文，本质上都在改它身上的零件。核心思想只有一个：**自注意力机制（Self-Attention）**——序列里每个 token 直接"看"其他 token，按相关性加权取信息：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

## 整体结构：从文本到下一个 token

一条文本在模型里走这条流水线：

```text
文本 → 分词（token） → embedding 向量 → N × decoder block → 最终归一化 → LM head（线性投影） → softmax → 下一个 token 的概率分布
```

![经典风格 Transformer 结构图（decoder-only 版）：左侧 token 序列经 embedding（E₁…E_N）输入，两层 Trm block 之间以三角状因果注意力箭头相连（每个 token 只看自己和左边），顶层输出 T₁…T_N；右侧放大的单个 block（N× 堆叠）：Inputs 经 Input Embedding，与 Positional Encoding（现代默认 RoPE）相加后进入 Multi-Head Attention 与 Feed Forward，各自带 Add & Norm 残差（原论文 Post-LN 布局，现代默认 Pre-Norm + RMSNorm），顶端经 Final Norm、Linear（LM head）、Softmax 得到下一个 token 的概率分布](/img/transformer-classic.svg)

读这张图：Trm 就是一个 decoder block，左侧三角状的箭头就是因果 mask——每个 token 只接收来自它自己和左边 token 的连线；图右是原论文的经典布局，Add & Norm ＝ 残差相加 + 归一化，norm 还放在子层输出侧（现代默认 Pre-Norm 会把它挪到输入侧，归一化一节展开）。

训练目标是**下一 token 预测**：拿海量语料，让模型在每个位置猜下一个词，猜错就用交叉熵修正。所有被我们称为"智能"的东西——翻译、写代码、推理——都是这一个简单目标在万亿 token 规模上的副产品。

## 谱系：三种 Transformer，为什么是 decoder-only 赢了

| 类型 | 代表 | 注意力方向 | 擅长 |
| --- | --- | --- | --- |
| encoder-only | BERT | **双向**（每个 token 看全句） | 理解类任务（分类、检索） |
| decoder-only | **GPT 系** | **因果**（只看左边） | 生成，一切 |
| encoder-decoder | T5 | 编码双向 + 解码因果 | 翻译式的"输入→输出"转换 |

decoder-only 成为主流不是因为它"理解力强"，而是三个工程理由：**训练目标与使用方式天然一致**（都是生成下一个 token）；**每个位置的预测都产生训练信号**（encoder-decoder 只有输出端有损失）；**结构最简单，scaling 最友好**。这条线的起点拆解见 [GPT-3 篇](/models/openai/gpt3-incontext)。

## 一个 decoder block 的内部

把 N 层里的任意一层打开，只有两种子层：**注意力**（token 之间交换信息）和 **FFN**（每个 token 独自加工信息）。每个子层外面都包着两样东西——**残差连接**和**归一化**：

$$
\begin{aligned}
x &= x + \text{Attention}(\text{norm}(x)) && \text{// token 之间交换信息} \\
x &= x + \text{FFN}(\text{norm}(x)) && \text{// 每个 token 独立加工}
\end{aligned}
$$

下面这张图把整体流水线和放大的单层画在一起，可以先扫一眼建立整体感，读完本节再回头对照细节：

![Transformer block 内部（Pre-Norm 布局）与整体流水线：文本经 tokenizer 切成 token、查 embedding 表变成向量序列并在此注入位置编码，进入 N 层 decoder block；放大的单层——x 经 RMSNorm 进因果自注意力（Q/K/V 三投影、softmax(QKᵀ/√dₖ)·V 加权求和、多头、因果 mask、KV cache）后残差相加，再经 RMSNorm 进 FFN（两层线性夹激活、参数约占三分之二）后残差相加，输出交给下一层；骨干之后经 final norm、LM head、softmax 得到下一个 token 的概率分布，训练目标是每个位置猜下一个词](/img/transformer-architecture.svg)

残差连接（$x = x + \cdots$）是深网络的命脉：它给梯度留了一条恒等通路，哪怕某层学坏了，信息也能绕过它往前传。归一化（`norm`）负责把每层的数值尺度拉回稳定区间——它放在子层的输入侧还是输出侧，是后文专门要讲的大事。

## 自注意力：token 之间怎么交换信息

注意力公式里的 $Q$、$K$、$V$ 是同一份隐状态经过三个不同投影得到的三个角色：**Q（Query）是"我要找什么"，K（Key）是"我这里有什么"，V（Value）是"找到后给你看的内容"**。每个 token 拿自己的 $Q$ 和所有 token 的 $K$ 算点积打分，softmax 归一化成权重，再按权重把所有 $V$ 加权求和——一次"可微分的检索"。

四个关键细节：

1. **多头（Multi-Head）**：把 $Q/K/V$ 拆成 $h$ 组独立的"头"，每组在自己的低维子空间里做一遍上面的检索，最后拼起来。不同头可以各管一摊——有的头盯语法、有的头追指代。现代模型的很多演进（GQA、MQA、MLA）本质上都在动"头怎么分组"——GQA 就是让多个 $Q$ 头共享同一组 $K/V$ 头，下面讲 KV cache 时会再遇到它；
2. **因果 mask**：decoder-only 模型里，每个 token 只允许看它左边的 token——这是生成式模型的自洽要求（预测下一个词时本来就没有"未来"可看）。训练时靠 mask 让全序列并行计算，推理时靠它保证每步只依赖已生成内容；
3. **除以 $\sqrt{d_k}$**：两个 $d_k$ 维向量点积的方差随维度线性增长，不缩放会让分数越来越大、softmax 饱和、梯度消失。这是让训练稳下来的最小改动；
4. **KV cache**：推理时每生成一个新 token，只有它的 $Q$ 需要新算，历史的 $K/V$ 直接缓存复用。这块缓存的体积随上下文线性膨胀，**后端所有"省注意力"的机制（GQA、滑窗、MLA、线性注意力）本质上都在压它**。

## FFN：每个 token 的独立加工

注意力负责"交换"，FFN 负责"加工"：两层线性变换夹一个非线性激活，隐层通常是模型宽度的 4 倍，占全模型参数量的大头（约 2/3）。可以把它理解成每个 token 过一遍"知识库"——事实性知识大量存储在 FFN 权重里。

它也是后续改造最密集的部件：激活函数从 ReLU 换成 SwiGLU（[LLaMA 四件套](/models/meta/llama)之一），稠密 FFN 换成稀疏 MoE（[Mistral 的 Mixtral](/models/mistral)、[DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3)）。

## 归一化与稳定化：位置、算法与注意力内部

归一化容易讲乱，是因为它其实是**两个独立的问题**：norm 放在哪（布局），norm 算什么（算法）。

### 位置：Post-LN → Pre-Norm

原始 Transformer 把 norm 放在子层**输出侧**（Post-LN）：$x = \text{norm}(x + \text{Attention}(x))$。问题是 norm 挡在残差的回路上，层数一深，梯度穿过层层 norm 后越来越弱，深网络训不动。

**Pre-Norm** 把 norm 挪到子层**输入侧**：$x = x + \text{Attention}(\text{norm}(x))$。这样每个子层都自带一条干净的恒等通路——$x$ 原样加进输出，梯度可以无损直达底层。GPT-2 起它成为默认布局，"几十层上百层的网络能训"由此解封。代价是模型输出端通常要补一个 final norm 把尺度拉回来。

### 算法：LayerNorm → RMSNorm

确定了放哪，下一个问题是每次归一化**算什么**。LayerNorm 对每个 token 的向量做三件事：减均值、除标准差、再用一对可学习的缩放/平移参数拉回分布。

**RMSNorm** 把前两步砍成一步——只除均方根（Root Mean Square）：

$$
\text{RMSNorm}(x) = \frac{x}{\mathrm{RMS}(x)} \cdot g, \qquad \text{其中 } \mathrm{RMS}(x) = \sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2}
$$

均值中心化没了，平移参数也没了：少一次统计、少一份参数，训练稳定性没有损失。**省掉的东西没有换来质量下降**——这正是它被 [LLaMA](/models/meta/llama) 定为默认配方、随后开源界全员跟进的原因。

### attention 内部：QK-Norm 与 softcap

还有一类稳定化发生在注意力**内部**：$Q \cdot K$ 点积的 logits 会随训练无界增长，轻则训练不稳，重则数值溢出。两种解法思路相反——**QK-Norm** 在 $Q/K$ 投影之后直接归一化，让分数从源头有界；**softcap**（Gemma 系）在输出端用 tanh 事后压幅。同一个问题的"事前预防"与"事后补救"，详细对照见 [Gemma 4 31B 篇](/models/gemma-4-31b)。

## 位置编码：告诉模型 token 的顺序

注意力本身对顺序完全无感（打乱输入，输出不变），顺序信息必须额外注入。演化路线一句话：**绝对位置编码**（GPT-2/3 给每个位置学一个向量，简单但上下文锁死）→ **RoPE 旋转位置编码**（把位置信息以旋转形式注入 $Q/K$ 点积，天然带相对位置性质，还支持训练后外推/插值拉长上下文）。

这条线为什么重要：LLM 的"上下文长度之战"（8K → 128K → 1M）打的全部基础就是 RoPE 的可缩放性。细节见 [GPT-3 篇](/models/openai/gpt3-incontext)（旧路线的极限）与 [LLaMA 篇](/models/meta/llama)（RoPE 定型）。旋转机制、频谱结构、p-RoPE 与缩放外推的完整讲解见 [位置编码与 RoPE](/llm-basics/rope)。

## 现代模型 = 这副骨架 + 一串改造

读完上面，你已经有了读所有现代架构报告的坐标系。2026 年的旗舰模型，骨架和 2017 年没有本质区别，变化全部发生在零件级：

<div className="table-scroll">

| 零件 | 原始 Transformer | 现代默认 | 改造出处 |
| --- | --- | --- | --- |
| 位置编码 | 绝对学习式 | RoPE | [LLaMA](/models/meta/llama) |
| 归一化 | Post-LN | Pre-Norm + RMSNorm | [LLaMA](/models/meta/llama) |
| FFN | ReLU 4× 稠密 | SwiGLU / 稀疏 MoE | [LLaMA](/models/meta/llama) / [Mistral](/models/mistral) / [DeepSeek](/models/deepseek/deepseek-v2-v3) |
| 注意力 | 全量 MHA | GQA / 滑窗 / MLA / 线性注意力 | [LLaMA](/models/meta/llama) / [Mistral](/models/mistral) / [DeepSeek](/models/deepseek/deepseek-v2-v3) / [Qwen](/models/qwen3-8-27b) |
| 输出端稳定化 | 无 | softcap / QK-Norm | [Gemma 4](/models/gemma-4-31b) |

</div>

完整的"问题 → 解法演化"索引见[基座模型总览](/models/)的机制演化导读表；想按时间线读架构，就从 [GPT-3 篇](/models/openai/gpt3-incontext)开始顺着机制表走。

## 延伸阅读

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)（2017）——原始论文，Post-LN 与 encoder-decoder 的出处
- Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（2019）——GPT-2，Pre-Norm 与 decoder-only 路线的定型
- 站内进阶：[GPT-3：稠密 Decoder 与上下文学习](/models/openai/gpt3-incontext) · [LLaMA 系列架构](/models/meta/llama) · [基座模型总览](/models/)
