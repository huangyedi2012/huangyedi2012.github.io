---
draft: true
sidebar_position: 3
title: 推理并行：张量、流水、专家并行与 MoE 推理
description: 模型一张卡装不下或太慢时怎么切——推理版张量并行（每层两次 AllReduce、为什么留在节点内）、流水线并行（通信少但有气泡）、MoE 的专家并行与 AllToAll，不同并行的延迟代价与选型；以及 MoE 推理的专项账：显存要装全部专家、算力只花在激活部分、低并发与高并发下的瓶颈不同
keywords: [推理并行, 张量并行, tensor parallelism, 流水线并行, pipeline parallelism, 专家并行, expert parallelism, AllToAll, MoE 推理, MoE serving, 专家卸载, offload, 多卡推理, 多机推理, TP, PP, EP]
---

# 推理并行：张量、流水、专家并行与 MoE 推理

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同专题的《自回归推理：Prefill 与 Decode 两阶段》（规划中）；训练侧的 [张量并行](/llm-training/distributed-training/tensor-parallel)、[流水线并行](/llm-training/distributed-training/pipeline-parallel)、[集合通信操作](/llm-training/distributed-training/collectives)。
- **要回答的问题**：推理的张量并行和训练的有什么不同？7B 模型要不要切到两张卡？MoE"激活参数很少"，为什么部署起来反而更麻烦？
- **与站内其他文章的分工**：切法的原理与通信原语在训练专题已经讲透。本篇只讲推理场景的差别、选型，以及 MoE 推理这个专项。

## 大纲（建议）

1. 推理并行的前提：没有反向与优化器状态；权重 + KV 是显存大头
2. 张量并行：每层前向两次 AllReduce；延迟随卡数增长、带宽要求高 → 留在节点内
3. 流水线并行：只传激活、通信少；decode 下气泡被放大，靠 micro-batch 填
4. MoE 推理：专家并行（每层 AllToAll 路由）、负载倾斜与热点专家、专家卸载到主机内存
5. MoE 的两本账：显存正比于总参数、算力与带宽正比于激活参数；并发高时 AllToAll 成为主导
6. 选型：单卡放得下就别切；放不下先张量并行（节点内）再流水 / 专家并行（跨节点）
7. 速查表

## 参考材料

- Shoeybi et al., 2019, Megatron-LM
- vLLM、SGLang、TensorRT-LLM 关于张量并行与专家并行部署的文档
- DeepSeek 开源周（2025）关于专家并行推理部署的分享
