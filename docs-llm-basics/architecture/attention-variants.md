---
draft: true
sidebar_position: 2
title: 注意力的省法：GQA、MLA、滑窗与线性注意力
description: 注意力的二次方计算与线性增长的 KV Cache 是两笔开销，现代模型沿四条路线省——MQA / GQA 减少 KV 头、MLA 低秩压缩 KV、滑窗与稀疏注意力缩小看的范围、线性注意力与 SSM 把历史压成固定大小的状态；每种省法的代价，以及混合架构的由来
keywords: [GQA, MQA, MHA, MLA, 多头潜在注意力, 滑动窗口, sliding window, 稀疏注意力, 线性注意力, linear attention, SSM, Mamba, RWKV, Gated DeltaNet, 混合架构, KV Cache]
---

# 注意力的省法：GQA、MLA、滑窗与线性注意力

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Transformer 架构](../transformer.md)——多头注意力与 KV cache 两个词。
- **要回答的问题**：MHA → MQA → GQA 每一步在省什么、丢了什么？MLA 为什么能把 KV Cache 压掉九成多却不掉点？滑窗层叠起来为什么能看见远处？线性注意力为什么通常要和全注意力混着用？
- **与站内其他文章的分工**：各厂商的取舍与实测见 [LLaMA 篇](/models/meta/llama)（GQA 的 KV 账）、[DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3)（MLA、DSA）、[Gemma 4 31B](/models/gemma-4-31b)（滑窗 + 全局交错）、[Qwen3.8](/models/qwen3-8-27b)（Gated DeltaNet 混合架构）。本篇讲四条路线的统一地图；引擎怎么管 KV Cache 是「LLM 推理」专题的事。

## 大纲（建议）

1. 两笔开销：注意力矩阵的 O(n²) 计算与 O(n) 的 KV Cache
2. 省 KV 头：MQA（所有 Q 头共用一组 KV）→ GQA（分组共享）；从 MHA checkpoint 续训转换
3. 省 KV 维度：MLA 把 K / V 联合投影到低秩潜在向量，缓存潜在向量而非 K / V；与 RoPE 的兼容处理一段带过
4. 省范围：滑动窗口、局部 / 全局层交错（感受野叠加）、GPT-3 式交替稀疏、DSA 一类的稀疏索引
5. 省状态：线性注意力与 SSM（Mamba、RWKV、Gated DeltaNet）——历史压成固定大小的状态；代价是精确检索与复制变弱
6. 混合架构：多数层用线性层、少数层保留全注意力（Qwen3.8 的 48 比 16）
7. 对照表：每种方法省什么、代价是什么、谁在用
8. 名词速查

## 参考材料

- Shazeer, 2019, Fast Transformer Decoding: One Write-Head is All You Need（MQA）
- Ainslie et al., 2023, GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints
- DeepSeek-V2（2024）的 MLA；DeepSeek-V3.2（2025）的 DSA
- Beltagy et al., 2020, Longformer；Jiang et al., 2023, Mistral 7B（滑动窗口）
- Katharopoulos et al., 2020, Transformers are RNNs；Gu & Dao, 2023, Mamba；Yang et al., 2024, Gated DeltaNet
- Merrill, Sabharwal & Smith, 2024, The Illusion of State in State-Space Models；Jelassi et al., 2024, Repeat After Me
