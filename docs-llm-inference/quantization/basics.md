---
draft: true
sidebar_position: 2
title: 量化原理：数值格式、缩放因子与粒度
description: 量化的最小知识——FP32 / BF16 / FP16 / FP8 / INT8 / INT4 的位宽与动态范围、对称与非对称量化、scale 与 zero-point 的求法（min-max、MSE、校准集）、per-tensor / per-channel / per-group 粒度为什么决定精度、离线 PTQ 与 QAT 的区别，以及"为什么 LLM 可以压到 4-bit"
keywords: [量化, quantization, FP8, INT8, INT4, BF16, FP16, 数值格式, 对称量化, 非对称量化, scale, zero-point, 校准, per-channel, per-group, 离群值, outlier, 训练后量化, PTQ, QAT, 量化感知训练]
---

# 量化原理：数值格式、缩放因子与粒度

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：「LLM 基础」专题的《算力基础》（规划中）；[Transformer 架构](/llm-basics/transformer)。
- **要回答的问题**：4-bit 怎么表示成千上万种不同的权重值？离群通道为什么是量化误差的主要来源？group size 选 64 还是 128 意味着什么？量化后快在哪——省的是显存、带宽，还是算力？
- **与站内其他文章的分工**：QLoRA 的 NF4 与双重量化（训练侧）见 [参数高效微调](/llm-training/fine-tuning/peft)；FP8 训练的工程实践见 [DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3)。本篇讲通用原理。

## 大纲（建议）

1. 数值格式：位宽、指数与尾数；BF16 与 FP16 的取舍；FP8 的 E4M3 / E5M2；整数的均匀刻度
2. 线性量化公式：缩放因子与零点；对称与非对称
3. 缩放因子怎么定：min-max、MSE 搜索、校准集；逐层误差怎么量
4. 粒度：per-tensor → per-channel → per-group；越细越准，元数据也越多
5. 离群值：LLM 权重与激活里的离群通道；为什么要混合精度（留一小部分高精度列）
6. PTQ 与 QAT：训练后量化、量化感知训练；GPTQ 的逐列误差补偿思路（一段，细节交方案篇）
7. 量化到底省什么：权重与 KV 的字节数、带宽 → decode 提速；只有硬件原生支持的低比特才有算力收益
8. 名词速查

## 参考材料

- Jacob et al., 2018, Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference
- Dettmers et al., 2022, LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale
- Xiao et al., 2022, SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models
- Dettmers et al., 2023, QLoRA（NF4）；Micikevicius et al., 2022, FP8 Formats for Deep Learning
