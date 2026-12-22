---
slug: /qwen3-8-27b
sidebar_position: 2
title: Qwen3.8-27B 与 Qwen3.5 系列
description: 阿里的开源基座深度解读：64 层混合架构（48 Gated DeltaNet 线性注意力 + 16 full attention）的原理与取舍、原生多模态与 MTP、微调与服务工程要点
keywords: [Qwen3.8, Qwen3.5, Qwen3.8-27B, Gated DeltaNet, 线性注意力, 混合架构, MTP, 多 token 预测, 视觉塔, chat base 差异, Apache-2.0]
---

# Qwen3.8-27B 与 Qwen3.5 系列

Qwen3.x 是阿里通义的开源家族，也是被微调最多的开源基座之一。这一代的标志是**线性注意力**进入主流：旗舰 Qwen3.8-27B 的 64 层里只有 16 层是标准注意力，其余 48 层换成了 Gated DeltaNet——序列越长，省得越多。

| 项目 | Qwen3.8-27B | Qwen3.5 系列 |
| --- | --- | --- |
| 开发者 | 阿里巴巴通义 | 阿里巴巴通义 |
| 尺寸 | 27B（稠密） | 0.8B / 2B / 4B / 8B / 9B（base 与 instruct/chat 双版本） |
| 层数 | **64 层 = 48 Gated DeltaNet + 16 full attention**（约 3:1 交错） | 同代混合架构的缩小版（小型号同样含 DeltaNet 层） |
| 骨干体积 | 约 25.6B（bf16 权重 49–51 GiB） | 4B 约 8 GiB、9B 约 18 GiB（bf16） |
| 原生能力 | 文本为主（下游可加视觉塔） | **原生带视觉塔 + MTP 多 token 预测头** |
| 许可 | Apache-2.0 | Apache-2.0 |

## 家族地图

```
Qwen3.5（0.8B / 2B / 4B / 8B / 9B）   ← 小型号，base + chat 双版本，原生多模态
    └── 适合轻量微调与端侧部署
Qwen3.8-27B                            ← 旗舰，稠密，长文档与代理任务的主力
    └── 全参微调与蒸馏的常见起点
```

## 混合架构详解：48 Gated DeltaNet + 16 full attention

64 层按 **约 3:1 交错**排布两种层：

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

1. **状态大小恒定**——每层只需要一份 $S$，解码与长序列的显存占用与长度无关；
2. **prefill 快**——训练用分块并行（chunk-parallel）实现，长文档吞吐有优势；
3. **精确检索变弱**——"逐字引用第 3,000 个 token"这类精确回忆任务，固定状态装不下，这正是保留 16 层 full attention 的原因：混合架构在检索类任务上接近纯 full attention，远好于纯线性。

## 原生多模态与 MTP

- **视觉塔**：Qwen3.5 系列原生多模态，图像输入与文本走同一序列；
- **MTP 多 token 预测头**：为投机解码准备的附属头——主模型一次出多个草稿 token、MTP 头并行验证，生成速度可提升数倍。不需要生成的应用可以移除它，省下显存；
- **chat 模板与 thinking 模式**：chat 版带模板和可开关的思考链，模板与开关必须训练/评测/服务三侧一致。

## 微调与服务工程要点

- **起点选 chat 版，不要 base 版。** 这是实证最充分的结论：chat 起点的下游得分一致更高（各家的消融普遍在 +2 到 +6 分），而 base 版在某些输出形态上会系统性崩坏（比如把"是/否"读成量表分布时，base 版会塌到正类基率）；
- **27B 全参微调学习率要压得很小**：典型配置 backbone 在 1e-6 到 3e-6 量级、输出头可到 1e-4；小型号 LoRA rank 16 就够；
- **LoRA 的作用层要覆盖 DeltaNet 投影**：线性注意力层的投影名（`in_proj_qkv / in_proj_z / out_proj`）与标准注意力（`q/k/v/o_proj`）不同，只挂 q/k/v 会漏掉约 3/4 的层。完整目标应同时包含 DeltaNet 投影、注意力投影与 MLP（`gate/up/down_proj`）；
- **候选 logits 用 fp32 计算**：避免 bf16 舍入影响小概率排序；
- **上下文与序列长度**：训练常见配置在 30k 级序列；更长上下文可通过外推扩展；
- **量化兼容性好**：社区报告 8-bit 量化与原模型输出完全一致，FP8 在基准上不掉分。

## 与 Gemma 4 对比

| | Qwen3.8-27B | [Gemma 4 31B](/models/gemma-4-31b) |
| --- | --- | --- |
| 长序列方案 | 48 层线性注意力（固定状态） | 50 层 sliding-window（1,024 窗口） |
| 精确层 | 16 层 full attention | 10 层 global attention（head dim 512） |
| 双向化改造点 | 16 层 full attention 去 causal mask | 10 层 global 层去 causal mask |
| 输出端 | 无 softcap（读出头按需自带） | final logit softcap（$30\tanh$） |
| 多模态 | 3.5 系原生视觉塔 + MTP | 原生视觉编码器 |
| 许可 | **Apache-2.0** | Gemma 条款 |
| 生态位 | 中小型号微调生态最广、商用门槛最低 | 31B 级长文档任务的常见旗舰 |

两条路线的分歧点只有一个：**长序列的状态放哪**。Gemma 把历史"截短"（滑窗），Qwen 把历史"压缩"（固定状态）；两者都比纯 full attention 便宜，也都需要少数精確层兜底。

## 原文

- Qwen 官方模型卡与 GLiDE 论文（[arXiv:2611.26509](https://arxiv.org/html/2611.26509v1)）中的架构描述
- Gated DeltaNet 机制：Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464)（2024）；[Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)（2024）
- 分块并行训练库：[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
