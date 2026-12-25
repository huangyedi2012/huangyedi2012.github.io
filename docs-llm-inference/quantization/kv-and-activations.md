---
draft: true
sidebar_position: 4
title: KV Cache 与激活量化：FP8 Attention 与 W8A8
description: 权重之外的另一半——KV Cache 量化到 FP8 / INT4 怎么做、K 与 V 的差别和离群通道的保留；激活量化（W8A8、FP8 GEMM）为什么能让 prefill 和 decode 都提速、要先过 SmoothQuant 这样的离群值处理；以及权重、KV、激活的量化该怎么组合（W4A16、W4A8 这些记号怎么读）
keywords: [KV Cache 量化, KV quantization, KIVI, FP8 attention, 激活量化, W8A8, FP8 GEMM, SmoothQuant, 混合精度推理, W4A16, W4A8, per-channel key, Transformer Engine]
---

# KV Cache 与激活量化：FP8 Attention 与 W8A8

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同分类的《量化原理：数值格式、缩放因子与粒度》；同专题《KV Cache 管理》（规划中）。
- **要回答的问题**：KV 压到 4-bit 之后长上下文还准吗？为什么 K 按通道量化、V 按 token 量化？只量化权重时 decode 快了，prefill 为什么没快？W4A8、W4A16 这些记号怎么读？
- **与站内其他文章的分工**：靠淘汰 token 来压缩 KV 见《KV Cache 管理》（规划中）。本篇只讲低比特存储与激活量化。

## 大纲（建议）

1. 记号：W4A16、W8A8、KV8 / KV4 的读法；权重、激活、KV 三个量化对象
2. KV 量化：K 的通道维有离群值 → K 按通道、V 按 token；FP8 KV 与 INT4 KV 的精度对比；sink token 保留高精度
3. 对长上下文与多轮对话的影响：误差累积、什么时候退回 BF16
4. 激活量化：为什么激活难量化（动态范围随输入变）；SmoothQuant 把缩放从激活迁到权重
5. FP8 GEMM 与 FP8 Attention：prefill 提速的来源；缩放粒度（per-tensor / per-block）
6. 组合策略：decode 受带宽限制 → 权重与 KV 低比特最有效；prefill 受算力限制 → FP8 计算最有效
7. 速查表

## 参考材料

- Liu et al., 2024, KIVI
- Xiao et al., 2022, SmoothQuant
- Hoefler et al., 2021, Sparsity in Deep Learning（离群值的来龙去脉）
- NVIDIA Transformer Engine 与 vLLM 的 FP8 文档
