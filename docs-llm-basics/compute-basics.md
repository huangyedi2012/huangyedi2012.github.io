---
draft: true
sidebar_position: 3.5
title: 算力基础：FLOPs、显存带宽与 Roofline
description: 读懂 LLM 的性能账先要读懂硬件——峰值算力与内存带宽从哪来、不同精度（FP32 / BF16 / FP8 / INT8）的峰值差多少、算术强度与 Roofline 模型、算力受限与访存受限怎么判别，GPU / 显存 / 互联的层级；训练与推理两本账共用的地基
keywords: [FLOPs, 显存带宽, memory bandwidth, Roofline, 算术强度, arithmetic intensity, 算力受限, 访存受限, memory-bound, compute-bound, MFU, HBM, Tensor Core, FP8, BF16, NVLink, PCIe, RDMA, GPU]
---

# 算力基础：FLOPs、显存带宽与 Roofline

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Transformer 架构](./transformer.md)——知道模型里全是矩阵乘法即可。
- **要回答的问题**："近 1000 TFLOP/s"和"几 TB/s"分别意味着什么？同一个 GPU，训练能用到一半峰值、逐 token 解码却用不到十分之一，为什么？为什么量化能让解码明显变快，对预填充的帮助却小得多？
- **与站内其他文章的分工**：训练侧的账（16 字节/参数、6ND、MFU）见 [分布式训练综述](/llm-training/distributed-training/overview) 与 [混合并行与工程实践](/llm-training/distributed-training/practice)；推理侧的账在「LLM 推理」专题的《推理性能与成本账》（规划中）。本篇只讲硬件与 Roofline 这一层，两边共用。

## 大纲（建议）

1. 两个峰值：FLOP/s 与 B/s；一张数据中心 GPU 的规格表怎么读
2. 精度决定峰值：FP32 / TF32 / BF16 / FP8 / INT8 下 Tensor Core 的吞吐阶梯；尾数位宽与动态范围的直觉
3. 算术强度：每读一个字节做多少次运算；矩阵-向量乘（batch 为 1）与矩阵-矩阵乘的天壤之别
4. Roofline：一张图判断受限于算力还是带宽；延迟与带宽不是一回事
5. 显存层级：SRAM、HBM、主机内存的容量与带宽量级——KV Cache 落在哪一层意味着什么
6. 互联层级：NVLink、PCIe、RDMA 网络的带宽量级，决定并行能跨多远
7. 套回 LLM：前向约 2 FLOPs/参数/token；训练 6ND、推理 2N；MFU 与"带宽利用率"是同一把尺子的两种刻度
8. 实践：用带宽账估算解码速度上限（带宽 ÷ 模型字节数）
9. 名词速查

## 参考材料

- Williams, Waterman & Patterson, 2009, Roofline: An Insightful Visual Performance Model
- Micikevicius et al., 2022, FP8 Formats for Deep Learning
- 站内：[反向传播与梯度](/llm-training/gradient-optimizer/backpropagation)（"前向 2、反向 4"的来由）
- 实物：一张 H100 级与一张 Blackwell 级 GPU 的官方规格表（算力、HBM 带宽、NVLink 带宽）
