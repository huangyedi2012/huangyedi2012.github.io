---
sidebar_position: 2
title: DeepSeek-V2/V3：MLA 与细粒度 MoE（2024）
description: DeepSeek-V2/V3 技术报告拆解——MLA 多头潜在注意力如何把 KV cache 压掉 93%、细粒度专家与共享专家、无辅助损失负载均衡、MTP 多 token 预测，以及 FP8 训练与 2.788M H800 小时的工程账
keywords: [DeepSeek-V2, DeepSeek-V3, MLA, 多头潜在注意力, KV cache, 细粒度专家, 共享专家, 负载均衡, MTP, 多 token 预测, FP8 训练, 技术报告]
---

# DeepSeek-V2/V3：MLA 与细粒度 MoE（2024）

:::note[承上启下]
DeepSeek 是唯一一家把每一代都写成完整架构论文的开源厂商。V2/V3 两篇报告里的三个机制——MLA、细粒度专家、MTP——就是后来 V3.2 [DSA 稀疏注意力](/models/deepseek)和 [Qwen3.5](/models/qwen3-8-27b) 混合架构的直接对标对象。
:::

如果说 Mistral 定义了"开源 MoE 的雏形"，DeepSeek-V2/V3 就把它推进到"生产级配方 + 极致成本"。两份报告都是后续所有 MoE 论文的引用基准。

## 两代速览

| 项目 | DeepSeek-V2（2024-05） | DeepSeek-V3（2024-12） |
| --- | --- | --- |
| 参数 | 236B 总量 / **21B 激活** | 671B 总量 / **37B 激活** |
| 注意力 | **MLA**（多头潜在注意力） | MLA |
| MoE | 160 路由专家 + 2 共享，top-6 | **256 路由专家 + 1 共享，top-8** |
| 上下文 | 128K | 128K（YaRN 两阶段扩展） |
| 训练成本 | — | **2.788M H800 小时 ≈ $5.58M**（14.8T tokens） |

## MLA：把 KV cache 压掉 93%

KV cache 是推理成本的大头：每 token 每层都要存全部头的 K/V。MLA（Multi-head Latent Attention）的做法是**把 K/V 联合投影到一个低秩潜在向量**：

$$
c_{KV} = W_{DKV}\, h_t \qquad k_t = W_{UK}\, c_{KV} \quad v_t = W_{UV}\, c_{KV}
$$

缓存里只留 $c_{KV}$（每 token 每层一个固定小向量），用的时候再升维还原出各头的 K/V——**存的是压缩包，用的是解压件**。带来的直接收益（V2 报告口径）：KV cache 缩减 **93.3%**，生成吞吐 **5.76×**。

一个实现难点：RoPE 的旋转是位置相关的矩阵，无法像上面那样先压缩后还原。V2 的答案是**解耦 RoPE**——把位置信息单独走一个小的 Q/K 分支，内容部分照常压缩。这个"内容走压缩、位置走旁路"的设计是 MLA 的精髓。

对比时间线：GQA 是"少存几份 K/V"（[LLaMA/Mistral](/models/mistral)），MLA 是"K/V 先压后存"——压缩率一个数量级，代价是推理端多两次小矩阵乘（可被吸收进投影）。后来 [Qwen3.8 的 GDN](/models/qwen3-8-27b) 走的是另一条路（固定循环状态），三条路线的对照是读 2026 模型卡片的主线。

## 细粒度专家与负载均衡

- **细粒度专家分割**：把传统的大专家切小（V3：256 个路由专家，每 token 激活 top-8）。小专家组合数更多，同等激活量下表达更灵活；
- **共享专家**：1–2 个所有 token 必过的专家，承接通用计算，路由专家专注差异化知识；
- **无辅助损失负载均衡**：Mixtral 用辅助损失拉均匀，但辅助损失会干扰主目标。V3 改为**只给每个专家的路由分加一个可调偏置**：过热的专家偏置调低、过冷的调高——偏置不进前向计算，均衡与模型质量解耦；
- **节点受限路由**：每 token 的专家限制在最多 4 个节点内，控制跨机通信。

## MTP 与 FP8 训练（V3）

- **MTP 多 token 预测**：主模型之外挂一个浅层 MTP 模块，训练时同时预测下一个位置的 token。预训练信号更密、数据利用更高；推理时可保留作[投机解码](/llm-inference/decoding)的草稿头（[Qwen3.5](/models/qwen3-8-27b) 同款思路）；
- **FP8 混合精度**：首个公开的大规模 FP8 训练配方之一（细粒度量化 + 提升累加精度），配合 DualPipe 双管道调度把通信与计算重叠；
- **成本公开**：671B 模型、14.8T tokens，总计 2.788M H800 小时（约 $5.58M 租金价）——这份透明把"开源追平闭源还要便宜一个数量级"变成了可核算的事实。

## 与 R1 的关系

R1（2025-01）没有改 V3 的架构——纯 RL 后训练出推理能力。**架构（V2/V3）与训练范式（R1）是两条线**，后者归[演进路径](/models/deepseek)讲。

## 原文

- DeepSeek-AI, [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)（2024-05）
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（2024-12）
