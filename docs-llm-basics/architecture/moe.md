---
draft: true
sidebar_position: 3
title: 混合专家（MoE）：参数很大，算得很少
description: 把 FFN 换成一堆专家、每个 token 只激活其中几个——门控与 top-k 路由怎么工作、总参数与激活参数的区别、负载不均衡为什么会拖垮训练（从辅助损失到无辅助损失均衡）、细粒度专家与共享专家的由来，以及 MoE 在训练与推理两端的代价
keywords: [MoE, 混合专家, Mixture of Experts, 路由, router, top-k, 负载均衡, 辅助损失, 无辅助损失, 细粒度专家, 共享专家, 激活参数, Switch Transformer, Mixtral, DeepSeekMoE, 专家并行]
---

# 混合专家（MoE）：参数很大，算得很少

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Transformer 架构](../transformer.md)——FFN 是参数大头。
- **要回答的问题**：同样的算力，MoE 为什么能"更大"？路由器是怎么训练出来的？为什么趋势是专家更多、每个更小？为什么说 MoE 省的是算力，不省显存和带宽？
- **与站内其他文章的分工**：实例见 [Mistral 与 Mixtral](/models/mistral)（首个开源 MoE）与 [DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3)（细粒度专家、共享专家、无辅助损失均衡）；训练侧的专家并行见 [混合并行与工程实践](/llm-training/distributed-training/practice)；推理侧的 MoE 部署见「LLM 推理」专题的《推理并行》（规划中）。本篇讲通用原理。

## 大纲（建议）

1. 动机：稠密模型每个 token 都要过全部参数；MoE 把"知识容量"与"每 token 计算量"解耦
2. 结构：路由器打分 → top-k 选专家 → 加权求和；总参数与激活参数
3. 训练难点：负载不均衡、路由崩溃、token 丢弃；辅助损失均衡及其代价
4. 演化：Shazeer 2017 → GShard / Switch Transformer → Mixtral → 细粒度专家 + 共享专家 → 无辅助损失均衡
5. Scaling：MoE 的扩展规律；"等效稠密模型"怎么换算
6. 代价：显存要装全部专家、路由的 AllToAll 通信、微调不稳、专家负载倾斜
7. 读模型卡：从 "total / active" 两个数字算训练与推理的账
8. 名词速查

## 参考材料

- Shazeer et al., 2017, Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer
- Lepikhin et al., 2020, GShard；Fedus et al., 2021, Switch Transformers
- Jiang et al., 2024, Mixtral of Experts
- Dai et al., 2024, DeepSeekMoE；DeepSeek-V3 技术报告（2024）——无辅助损失的负载均衡
