---
sidebar_position: 2
title: Qwen3.8-27B 与 Qwen3.5 系列
description: 阿里的开源基座深度解读：64 层混合架构（48 Gated DeltaNet 线性注意力 + 16 full attention）的原理与取舍、MTP 与视觉塔、chat/base 起点的实证差异、微调与服务工程要点
keywords: [Qwen3.8, Qwen3.5, Qwen3.8-27B, Gated DeltaNet, 线性注意力, 混合架构, MTP, 多 token 预测, 视觉塔, chat base 差异, Apache-2.0]
---

# Qwen3.8-27B 与 Qwen3.5 系列

Qwen 系是决策模型开源生态里**铺得最广**的基座——从 0.8B 的入门款到 27B 的旗舰，榜上一半的条目都建在它上面，而且许可证是干净的 **Apache-2.0**（对比 Gemma 条款，这是大量团队选它的第一原因）。

| 项目 | Qwen3.8-27B | Qwen3.5 系列 |
| --- | --- | --- |
| 开发者 | 阿里巴巴通义 | 阿里巴巴通义 |
| 尺寸 | 27B（稠密） | 0.8B / 2B / 4B / 8B / 9B（base 与 instruct/chat 双版本） |
| 层数 | **64 层 = 48 Gated DeltaNet + 16 full attention**（约 3:1 交错） | 同代混合架构的缩小版（小型号同样含 DeltaNet 层） |
| 骨干体积 | 约 25.6B（bf16 权重 49–51 GiB） | 4B 约 8 GiB、9B 约 18 GiB（bf16） |
| 原生能力 | 文本为主，部分下游版本加视觉塔 | **原生带视觉塔 + MTP 多 token 预测头** |
| 许可 | Apache-2.0 | Apache-2.0 |

## 家族地图

```
Qwen3.5（0.8B / 2B / 4B / 8B / 9B）     ← 小型号，base + chat 双版本，原生多模态
    └── 大量决策模型的小尺寸档：Nimble-9B、JEV-9B、Lev(reflex-4b)、
        Kev 0.8B/4B/9B、Jebadiah 4B/9B、Perplexity flash(4B 蒸馏)
Qwen3.8-27B                             ← 旗舰，决策模型大尺寸档的事实标准
    └── GLiDE 27B、AutoJev-27B、OpenJev、Jebadiah-27b、Kev-27B、
        JEV-27B、Perplexity Decider v1.3
```

## 混合架构详解：48 Gated DeltaNet + 16 full attention

64 层不是一种注意力，而是两种按 **约 3:1 交错**排布：

- **48 层 Gated DeltaNet**（线性注意力）：把注意力换成一个**固定大小的循环状态**，逐 token 更新；
- **16 层 full attention**：标准 softmax 注意力 + KV cache，负责**精确认证**。

### Gated DeltaNet 是怎么工作的

传统 softmax 注意力把全部历史存成 KV cache（越长越大）；DeltaNet 思路是维护一个固定大小的矩阵状态 $S$，每个 token 对它做一次"擦除旧值再写入新值"的更新（简化形式）：

$$
S_t \;=\; \alpha_t\, S_{t-1}\,(I - \beta_t\, k_t k_t^\top) \;+\; \beta_t\, k_t v_t^\top
$$

- $k_t, v_t$ 是当前 token 的键/值，$\beta_t$ 控制**写入强度**；
- $\alpha_t \in (0,1)$ 是**门控遗忘**——决定旧信息保留多少，解决纯 DeltaNet"状态只进不出、越积越脏"的问题（Gated 变体的名字就来自它）；
- 读出时用 $q_t$ 查状态：$o_t = S_t^\top q_t$。

三个直接后果：

1. **状态大小恒定**——每层只需要一份 $S$，解码/读出显存与序列长度无关；像决策模型这种"读 30k token 的 state、只输出几个概率"的场景，省的都是真金白银；
2. **prefill 快**——训练用分块并行（chunk-parallel）实现，吞吐接近甚至超过标准注意力；
3. **精确检索变弱**——"逐字引用第 3,000 个 token"这类精确回忆任务，固定状态装不下，这正是保留 16 层 full attention 的原因：混合架构在检索类任务上接近纯 full attention，远好于纯线性。

### 对决策模型的具体好处

- **共享 state 更便宜**：所有问题共享的 state 前缀，48 层 DeltaNet 只需要一份固定状态（对比 full attention 逐层增长的 KV cache），问题数越多摊得越薄；
- **prefill-only 天然契合**：决策模型不逐 token 生成，DeltaNet 的优势（省解码显存带宽）全吃得到，劣势（生成质量）完全用不到；
- **训练侧支持成熟**：分块并行有 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 这类开源库（JEV-9B 的训练就用了 0.5.2 版）。

## MTP 头与视觉塔：下游社区普遍"做减法"

Qwen3.5 系列**原生带**两样生成时代的东西，决策模型社区拿到手普遍先拆掉或绕开：

- **视觉塔**：原生多模态。生成场景有用；决策场景大多用不到——JEV-9B 干脆移除视觉塔和 MTP head，只保留文本塔并冻结（语言权重与基座逐位一致）；
- **MTP 多 token 预测头**：为投机解码加速生成准备的附属头。决策模型单次前向读概率、不生成 token——MTP 完全闲置，移除可省显存。

另一个方向是"加法"：Perplexity 的 v1.3 在 Qwen3.8-27B 上接了独立视觉能力，Perplexity flash 则把 27B 蒸馏进 4B。

## 决策模型社区的实证经验

**起点选 chat 版，不要 base 版。** 这是证据最硬的一条：

- Lev：chat prompt 风格比 plain **高 5.7 分**；base 版微调后 Noul 直接崩到正类基率（0.292），Choice 却有 0.958——结论是"基座必须用 instruct 版"；
- Jebadiah：chat checkpoint 起点给 4B **+2.15** headline、9B +0.64；
- Kev 的 27B 用 Qwen 官方 **post-trained** 版做全参微调起点。

**全参与 LoRA 的分界。**

- 27B 全参微调学习率要压得很小：Kev 用 backbone **2e-6**、head 1e-4（8×H200，1,140 步）；
- 小型号 LoRA rank 16 就够：Kev、Nimble、Jebadiah 全是 r16（α32）；
- LoRA 的作用层要覆盖 DeltaNet 投影：JEV-9B 与 Jebadiah 都把 `in_proj_qkv / in_proj_z / out_proj` 与 `q/k/v/o_proj, gate/up/down_proj` 一起列进 target——**只挂 attention 的 q/k/v 会漏掉一半的层**。

**校准跟着基座走。** JEV-9B 冻结 Qwen3.5-9B 骨干，训练后 per-kind 温度拟合结果 ≈1.00——说明 Qwen3.5 的分布本身就是好的校准底子；JEV-9B 事后还验证了 System 2 能力零退化（HumanEval 与基座 164 个 completion 逐字节一致）。

**上下文与序列长度。** 下游训练普遍把序列压在 30k 级（Perplexity 训练用最长 30,720 token 的序列）；配合"问题清单在前、state 在后"的排布，一个请求塞几十个问题。

## 服务与工程要点

- **chat template 与 thinking 开关**：Qwen 的 chat 模板带 thinking 模式，决策场景统一 **thinking off**（Jebadiah 用 hash-pinned 的 prompt contract 保证训练/评测/服务字节级一致）；
- **候选 logits 用 fp32 计算**：Jebadiah 与 JEV-9B 都在 last hidden state 上以 fp32 算选项 logits，避免 bf16 舍入影响小概率排序；
- **单 token 标签**：选项标签（A、B、C…）必须验证是 tokenizer 里的单 token，读出头/pointer 才能稳定对齐（Karpo、Kev、Jebadiah 同款纪律）；
- **量化兼容性好**：Jebadiah 27B 的 GGUF Q8_0 与原模型 260/260 全一致；Kev 报告 FP8 量化后基准分不掉。

## 谁在用它

| 决策模型 | 用法 |
| --- | --- |
| [GLiDE 27B](/jev/open-source/glide) | 双向化 16 层 full attention + 255-way readout，多教师蒸馏 |
| [Perplexity Decider](/jev/open-source/perplexity-decider) | v1.3（27B 全参）+ flash（4B 蒸馏），gated |
| [AutoJev-27B](/jev/open-source/autojev) | 全参 SFT（agent 自主完成） |
| [OpenJev](/jev/open-source/openjev) | LoRA（会读截图的版本） |
| [Jebadiah](/jev/open-source/jebadiah) | chat 起点 + LoRA r16 + ordinal kernel |
| [Kev 27B](/jev/open-source/kev) | 全参微调 + 0.85/0.15 权重平均 |
| [Nimble](/jev/open-source/nimble) / [JEV-9B](/jev/open-source/autotrust-decider-mini-9b) / [Lev](/jev/open-source/lev) | 0.8B–9B 小型号 LoRA |

## 与 Gemma 4 对比

| | Qwen3.8-27B | [Gemma 4 31B](./gemma-4-31b.md) |
| --- | --- | --- |
| 长序列方案 | 48 层线性注意力（固定状态） | 50 层 sliding-window（1,024 窗口） |
| 精确层 | 16 层 full attention | 10 层 global attention（head dim 512） |
| 双向化改造点 | 16 层 full attention 去 causal mask | 10 层 global 层去 causal mask |
| 输出端 | 无 softcap（读出头自带） | final logit softcap（$30\tanh$） |
| 许可 | **Apache-2.0** | Gemma 条款 |
| 榜单占用 | 中小型号生态最广 | 大尺寸榜前 15 的一半以上 |

:::tip[一个趣闻]
Archer Hume 给 Jev 做分词器指纹时，在 192 个公开分词器里发现**最接近的是 Qwen**（415 条探测中 348 条一致）——虽然仍对不上，但这条线索一度是社区猜测 Jev 基座出身的起点。
:::

## 原文

- Qwen 官方模型卡与 GLiDE 论文（[arXiv:2611.26509](https://arxiv.org/html/2611.26509v1)）中的架构描述
- 混合架构的下游实证：Kev 27B 模型卡、Lev TRAINING.md、Jebadiah README
- Gated DeltaNet 机制：Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464)（2024）；[Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)（2024）
- 分块并行训练库：[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
