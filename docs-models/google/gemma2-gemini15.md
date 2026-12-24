---
sidebar_position: 2
title: Gemma 2 与 Gemini 1.5：蒸馏、交错注意力与百万上下文（2024）
description: Google 两份 2024 技术报告拆解——PaLM 前史与 Gemini 原生多模态、Gemini 1.5 的稀疏 MoE 与 1M 上下文先河（长上下文方法论）、Gemma 2 的局部/全局交错注意力、logit softcap 与蒸馏式预训练（Gemma 4 的直系来源）
keywords: [Gemma 2, Gemini 1.5, Gemini 1.0, PaLM, 知识蒸馏, 交错注意力, local attention, global attention, logit softcap, RoPE, 百万上下文, 稀疏 MoE, NIAH, 技术报告]
---

# Gemma 2 与 Gemini 1.5：蒸馏、交错注意力与百万上下文（2024）

:::note[为什么读 Google 系，以及为什么两份报告合写一篇]
两份报告恰好互补：Gemini 1.5 的报告讲里程碑不讲架构（注意力与专家数至今未公开），Gemma 2 的报告讲架构不讲里程碑——合起来才是 Google 2024 的完整一面。而 Gemma 2 的**局部/全局交错**和 **logit softcap** 在 2026 年的 [Gemma 4](/models/gemma-4-31b) 上原样存活；Gemini 1.5 开启的 1M 上下文竞赛则是[演进路径](/models/google)里 Google 线的转折点。
:::

Google 的架构演进有一条清晰的内部脉络：PaLM 打底（2022）→ Gemini 转原生多模态（2023）→ Gemini 1.5 攻长上下文与 MoE、Gemma 2 把同样的配方做小（2024）。这一篇把前三步讲清，第四步（Gemma 4/Qwen 时代）在[当代两篇](/models/gemma-4-31b)。

## 前史：PaLM 与 Gemini 1.0（2022–2023）

**PaLM（2022-04，540B）**在 LLaMA 配方定型之前就试出了几个关键零件。118 层稠密 decoder、RoPE、上下文 2,048，6,144 块 TPU v4 训成。它留给行业的零件：

1. **SwiGLU、RoPE、无 bias**——[LLaMA 四件套](/models/meta/llama)里有两件是 PaLM 先验的货；
2. **平行层**：attention 与 FFN 并行计算（`x + Attn(LN(x)) + FFN(LN(x))`）而非串联。更早的 GPT-J 已试过这个布局，PaLM 给了第一份规模化消融：质量基本不掉，串行依赖少一截、吞吐多拿约一成。后来者没有广泛跟进（串行至今仍是主流），但它证明了一件事——**层内怎么排布，本身就是可以拿来做交易的成本项**；
3. **上下文锁死 2,048**——同代通病，RoPE 缩放解封要等 Llama 3 的 8K→128K（机制见 [RoPE 基础篇](/llm-basics/rope)），再往下就是本文 Gemini 1.5 的 1M。

**Gemini 1.0（2023-12）**的技术报告把重心从架构转向**原生多模态**：Ultra / Pro / Nano 三档，从预训练起就联合文本、图像、音频、视频，而不是给语言模型事后挂一个视觉编码器。报告对架构着墨很少（MoE 未确认，上下文 32K），但立场自此定型：**多模态是训练目标，不是外挂附件**。这条立场决定了此后每一代 Gemini 的形态——2026 年的视觉 token 走同一条序列、`media_resolution` 控制视觉开销，根子都在这里。

## Gemini 1.5：百万上下文先河（2024-02）

| 项目 | 内容 |
| --- | --- |
| 架构 | **稀疏 MoE** decoder-only（Mixtral 同路线，具体专家数未公开） |
| 上下文 | 标准 128K，部署 **1M**，实验环境验证到 **10M** |
| 长文检索 | 大海捞针类任务在 1M 全长保持 **>99%** 召回 |
| 多模态 | 文本/图像/音频/视频统一进同一上下文 |

### 1M 的账

1M token 大约能装下 70 万词、11 小时音频、1 小时视频或 3 万行代码——"把整个代码库、整份案卷、一整天的录像一次读进来"从比喻变成了 API 参数。但**装得下不等于用得起**，长上下文的成本大头有两块：

- **注意力算力**：随序列平方增长；
- **KV 显存**：随序列线性增长，1M 上下文的 KV 是 8K 时代的两个数量级。

Gemini 1.5 的答案是把 FFN 侧换成稀疏 MoE（每 token 只激活一部分专家，账法见 [Mistral 与 Mixtral](/models/mistral)），省出来的算力预算拿去填长上下文——**"稀疏激活 + 长上下文"是同一次押注的两半**。至于注意力侧（什么注意力、KV 怎么管），报告至今未公开；这也是它必须与 Gemma 2 合写一篇的原因之一：Google 2024 年真正的架构细节在开源那份报告里。

### 长上下文的方法论

真正立住的不是 1M 这个数字，而是验证方法：

1. **大海捞针（NIAH）**：针埋在全长任意位置，1M 全长召回 >99%——同代 GPT-4 Turbo（128K）、Claude 2.1（200K）在各自档位已出现中段衰减；
2. **按时序检索（time-based recall）**：把针埋进乱序合成时序，考"按时间顺序找回来"——比"记住针在哪"更接近真实使用，1.5 Pro 同样占优；
3. **长上下文内学习**：只给一本小语种（Kalamang）语法书，模型在上下文里现学现翻，水平接近读过同一本书的人——上下文从"检索空间"升级为"学习材料"。

这套"受控检索任务而非笼统跑分"的测法后来成了长上下文报告的标配。两点历史地位：

1. **1M 上下文的行业先河**——比全行业早一年多，直接引发后来的[百万上下文竞赛](/models/)（2026 年 GPT-5.5、Opus 4.6、DeepSeek-V4 相继跟进）；
2. **长上下文的实证方法论**：用受控检索任务验证长度利用质量，而非只报最大窗口。

## Gemma 2：把前沿配方装进小模型（2024-06）

| 项目 | 内容 |
| --- | --- |
| 尺寸 | 2.6B / 9B / 27B（稠密） |
| 注意力 | **局部/全局交错**：局部层滑窗 4,096，全局层全量看，每隔一层交替 |
| 输出端 | **logit softcap**：注意力 logits 压到 ±50、最终 logits 压到 ±30（`30·tanh`） |
| 训练 | **知识蒸馏**：从更大的教师模型蒸馏，小模型质量逼近直接预训练 |
| 数据 | 2.6B 约 6T、9B 约 8T、27B 约 13T tokens |

骨架是 [LLaMA 四件套](/models/meta/llama)（RMSNorm、SwiGLU、RoPE、无 bias）+ GQA——2024 年的底座已无悬念，三份报告写出来都一样。真正的信息量在三件签名设计，也就是后来活到 Gemma 4 的三件：

### 交错注意力：1:1 的开局

每隔一层换一种注意力：滑窗层（窗口 4,096）管局部，全局层全量看。三处值得注意：

1. **与 Mistral 的分工不同**。[Mistral](/models/mistral) 把局部做到极致（全滑窗，远距信息靠深层逐层传递）；Gemma 2 的判断是纯滑窗的**多跳转发**在长距任务上会稀释掉链子，于是把全局层固定为序列里的"汇聚点"——远距关系不必挤几十跳滑窗，总有一层一步直达。**第一次把 1:1 交替做成开源标配**；
2. **RoPE 分两档**：滑窗层 θ=10⁴、全局层 θ=10⁶。全局层要在一层之内编码长距离关系，低频维度更多、外推更稳（机制见 [RoPE 基础篇](/llm-basics/rope)）。[Gemma 4](/models/gemma-4-31b) 全局层的 partial 0.25、θ=1e6 与这里是同一思路的延续；
3. **GQA 全系标配**：KV 头减半（27B：32 个 Q 头共享 16 个 KV 头），与滑窗一起压 KV 成本。

比例的后续走向（Gemma 3 论证"全局层是瓶颈"推到 5:1、Gemma 4 的 10:50）见 Gemma 4 篇——六年的方向始终一致：**全局层的数量是质量与成本的旋钮，一直在往局部侧拧**。

### logit softcap：给无界的分数封顶

两处 tanh 压幅：

- **注意力 logits**（QK 点积之后、softmax 之前）：$a \mapsto 50 \cdot \tanh(a/50)$；
- **最终 logits**（LM head 之后、softmax 之前）：$z \mapsto 30 \cdot \tanh(z/30)$。

动机：训练后期 logits 无界增长，softmax 分布越来越尖，数值溢出、训练不稳。tanh **单调**所以排序不变（该是什么 token 还是什么 token），**有界**所以分布不会无限尖锐（极端 token 被软性压制）。它与 QK-Norm 是同一问题的两个答案——softcap 在输出端事后压幅，QK-Norm 在 Q/K 投影后从源头归一（完整对照见 Gemma 4 篇）。±30 这个数字到 Gemma 4 原样保留，说明"训练稳 + 量化友好"在 2026 年依然是刚需。

工程上有代价：**softcap 需要专门的 fused kernel**。注意力端的压幅卡在 QK 点积和 softmax 之间，FlashAttention 最初不支持，社区 serving 一度只能回退 eager 或 memory-efficient attention；fp16 下 tanh 之前还可能先溢出，推理建议 bf16。"训练收益换部署麻烦"，这一件在 Gemma 4 篇的部署坑里还有回响（head dim 512 同样没有现成 kernel）。

### 蒸馏式预训练：小模型不从零学

Gemma 2 的预训练不是裸的 next-token：学生模型最小化自己与**更大教师**逐 token 分布的 KL 散度（教师是同分布预训练的更大模型，报告未点名是谁）。报告的消融结论：**同等数据同等算力，蒸馏一致优于直接 next-token**，学生越小收益越大。

意义超出训练技巧本身：这是"传送带"机制第一次在开源线上明确亮相——**前沿线验证配方 → 蒸馏下放进小模型**（两条线的分工见[演进路径](/models/google)）。Gemma 2 9B 的跑分压过同代 8B 级、27B 与两倍体量的模型同档，"小模型性价比"路线自此有了方法论，也解释了它为什么成为热门微调底座的前身。

另外两件小事：2B 档用 tied embeddings 省参数（9B/27B 解绑）；上下文 8K——**Gemma 2 没有继承 1M**。长上下文是 Gemini 线的招牌，开源线先把质量做实，长度留给后面几代。

## 同一条线，两只手（2024 年的 Google）

把两份报告摆在一起，2024 年 Google 的打法一目了然：

| | Gemini 1.5（闭源线） | Gemma 2（开源线） |
| --- | --- | --- |
| 押注 | 稀疏 MoE + 1M 上下文 | 交错注意力 + 蒸馏下放 |
| 尺寸 | 旗舰档（未公开） | 2.6B / 9B / 27B 稠密 |
| 长上下文 | **1M（行业先河）** | 8K |
| 角色 | 前沿验证：装得下、用得起 | 配方下放：验证过的做小 |

闭源线回答"前沿能走多远"（1M、多模态、MoE），开源线回答"验证过的配方能做多小"（蒸馏、交错注意力）。2026 年 [Gemma 4](/models/gemma-4-31b) 继承的三件签名——交错注意力、softcap、蒸馏——全部出自 Gemma 2 这份报告；1M 竞赛的起点则在 Gemini 1.5。**这就是两份报告合写一篇的原因：单看谁都不是 Google 2024 的完整故事。**

## 与同代对手的对照（2024）

| | Llama 3 | Mixtral | DeepSeek-V2 | Gemini 1.5 |
| --- | --- | --- | --- | --- |
| 注意力 | GQA | GQA + SWA | **MLA** | 未公开 |
| FFN | 稠密 | **8 专家 top-2** | 细粒度专家 top-6 | 稀疏 MoE |
| 长上下文 | 8K→128K | 32K | 128K | **1M** |
| 省钱的抓手 | 数据规模 | 激活稀疏 | KV 压缩 | 稀疏 + 长上下文产品化 |

四条路线在 2026 年都能找到直系后代——Llama 3 的数据配方进了各家 scaling 法则，Mixtral 的稀疏激活长成了开源 MoE 主流（[DeepSeek](/models/deepseek/deepseek-v2-v3)、Qwen 都是这条线的后人），DeepSeek-V2 的 MLA 活到 V3/V4，Gemini 1.5 的 1M 成了行业默认档。这正是按时间读架构报告的价值。

## 原文

- Chowdhery et al., [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)（2022-04）
- Gemini Team, [Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/abs/2312.11805)（2023-12）
- Gemini Team, [Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context](https://arxiv.org/abs/2403.05530)（2024-02）
- Gemma Team, [Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118)（2024-06）
