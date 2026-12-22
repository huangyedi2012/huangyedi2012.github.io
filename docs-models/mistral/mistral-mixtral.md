---
slug: /mistral
sidebar_position: 1
title: Mistral 7B 与 Mixtral：稀疏注意力与开源 MoE（2023）
description: Mistral 7B 与 Mixtral of Experts 两份报告拆解——GQA、滑动窗口注意力与 rolling buffer 缓存，以及开源稀疏 MoE 的路由、负载均衡与"激活参数"账法
keywords: [Mistral 7B, Mixtral, MoE, 混合专家, GQA, 滑动窗口注意力, SWA, rolling buffer, 路由, 负载均衡, 技术报告]
---

# Mistral 7B 与 Mixtral：稀疏注意力与开源 MoE（2023）

:::note[两篇报告的两个问题]
Mistral 7B 回答"**怎么把 7B 做到 13B 的效果**"——答案是省注意力；Mixtral 回答"**怎么把大模型做便宜**"——答案是稀疏激活。2026 年几乎所有效率创新都能追溯到这两篇。
:::

Mistral 是 2023 年下半年最有影响力的欧洲团队：一篇 7B 稠密、一篇稀疏 MoE，两份报告都很薄，但每一条设计都被后来者抄走了。

## Mistral 7B（2023-09）

| 项目 | 内容 |
| --- | --- |
| 参数 | 7.3B，32 层，d=4096 |
| 注意力 | **GQA**：8 组 KV 头共享 32 个 Q 头 |
| 上下文 | 滑动窗口 4096，配合 RoPE 缩放可外推 |
| 训练 | 未见公开精确 token 数，报告口径效果对标 Llama-2-13B、接近 Code-Llama-34B（代码） |
| 许可 | **Apache-2.0**（当时最强开源许可证的旗舰） |

三个值得照抄的细节：

1. **GQA 省 KV cache**：KV 头从 32 降到 8，缓存直接省 4 倍——延续 [LLaMA](/models/meta/llama) 70B 的做法并证明小模型也该用；
2. **滑动窗口注意力（SWA）**：每层只看前 4096 个 token。关键洞察是**感受野逐层叠加**：L 层之后理论感受野为 `L × 4096`，32 层足以覆盖 128K——远距信息靠深层传递，不必每层都全局看；
3. **Rolling buffer 缓存**：KV cache 按窗口大小循环复用，显存占用恒定为 `窗口 × 层数`，不再随序列长度线性涨。

SWA 这条线一路传到 [Gemma 4](/models/gemma-4-31b)（50 层滑窗 + 10 层全局）——"少数全局层兜底 + 多数滑窗省成本"的混合布局，起点就在这份报告。

## Mixtral 8x7B（2023-12）

| 项目 | 内容 |
| --- | --- |
| 结构 | 32 层；每层 FFN 换成 **8 个专家**，路由器每 token 选 **top-2** |
| 参数 | 总量 46.7B，**每 token 激活 12.9B** |
| 注意力 | GQA + SWA（同 Mistral 7B） |
| 上下文 | 32K |
| 效果 | 多数基准超 Llama-2-70B，推理成本只有 13B 级 |

MoE 的基本账法（此后所有 MoE 报告通用）：

- **稀疏激活**：参数量决定"知识容量"，激活量决定"FLOPs 成本"。Mixtral 用 13B 的算力调 47B 的知识；
- **路由器**：每层一个小线性层算 token 与各专家的匹配分，取 top-2 加权输出；
- **负载均衡辅助损失**：训练时给路由加一个均匀性惩罚，防止所有 token 挤进少数专家、其余专家"饿死"；
- **显存不省**：全部专家都要驻留显存——MoE 是**用显存换 FLOPs**，不是白赚。

## 遗产

1. **MoE 成为开源主流**：DeepSeek（[V2/V3 的细粒度专家](/models/deepseek/deepseek-v2-v3)）、Qwen3.5/3.8、Llama 4 全部走 Mixtral 开创的"开源稀疏 MoE"路线；
2. **SWA + GQA 成为效率标配**：与全局注意力交错使用的布局来自这里；
3. **激活参数的账法**：`总量/激活` 从此成为模型卡片的固定两列（如 Qwen3.8-Max 的 2.4T/95B）。

## 原文

- Jiang et al., [Mistral 7B](https://arxiv.org/abs/2310.06825)（2023-09）
- Jiang et al., [Mixtral of Experts](https://arxiv.org/abs/2401.04088)（2023-12）
