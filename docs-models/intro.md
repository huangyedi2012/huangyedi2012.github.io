---
sidebar_position: 0
slug: /
title: 基座模型
description: Gemma 4、Qwen3.8 等开源基座模型的架构解读——混合注意力、线性注意力、输出端设计与部署工程
keywords: [Gemma 4, Qwen3.8, Qwen3.5, 基座模型, 混合注意力, Gated DeltaNet, sliding-window, 架构解读]
---

# 基座模型

现代开源模型生态里，**Gemma 4** 与 **Qwen3.x** 是被微调和二次开发最多的两大家族。大量 2026 年的垂直应用模型——不管什么赛道——扒开应用层，骨干基本就是这两家。

这个主题从架构层面讲清它们：混合注意力怎么工作、线性注意力省在哪、输出端为什么要做 softcap、微调和服务时各自的工程要点。两家恰好代表了长序列架构演化的两条路线（**滑窗稀疏化** vs **线性注意力**），读懂一个就很容易读懂另一个。

## 文章列表

1. **[Gemma 4 31B 架构](./gemma-4-31b.md)**——60 层混合注意力（10 global + 50 sliding-window）、head dim 512、logit softcap、部署工程坑
2. **[Qwen3.8-27B 与 Qwen3.5 系列](./qwen3-8-27b.md)**——48 Gated DeltaNet + 16 full attention 的线性注意力混合架构、MTP 多 token 预测、chat/base 差异

这些基座之上长出了大量垂直应用模型；实践侧的案例可参考[开源复现综述](/jev/open-source/overview)。
