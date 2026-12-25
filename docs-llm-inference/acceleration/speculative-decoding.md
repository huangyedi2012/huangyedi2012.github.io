---
draft: true
sidebar_position: 2
title: 投机解码：一次前向验证多个 token
description: 解码慢是因为每步只出 1 个 token 还要读一遍权重——用便宜的草稿模型（小模型、n-gram、MTP 头、EAGLE）先猜几个、目标模型一次并行验证；接受率与草稿长度决定加速比，输出分布与目标模型完全一致（无损），并发高时收益消失，与约束解码组合要实测
keywords: [投机解码, speculative decoding, draft model, 草稿模型, 接受率, EAGLE, EAGLE-3, Medusa, MTP, 多 token 预测, n-gram, prompt lookup, 无损加速, 树形草稿]
---

# 投机解码：一次前向验证多个 token

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[解码策略](../decoding.md)（采样与分布）；同专题的《自回归推理：Prefill 与 Decode 两阶段》（规划中）。
- **要回答的问题**：加速比的公式是什么、为什么是无损的？草稿从哪来——单独训一个小模型、复用模型自带的 MTP 头、还是 n-gram 查表？为什么并发一高收益就没了？
- **与站内其他文章的分工**：MTP 作为训练目标见 [DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3) 与 [Qwen3.8](/models/qwen3-8-27b)；采样细节见 [解码策略](../decoding.md)。
- **发布后顺手改**：[DeepSeek-V2/V3](/models/deepseek/deepseek-v2-v3) 里"推理时可保留作投机解码的草稿头"的链接目前指向《解码策略》，届时改到本篇。

## 大纲（建议）

1. 机会：decode 一步一个 token、受限于访存；一次验证多个 token 几乎不多花时间
2. 流程：草稿猜若干个 → 目标模型并行前向 → 逐个比对接受 → 在第一个拒绝处重采样
3. 为什么无损：接受-拒绝规则保持目标分布（一小段推导）
4. 加速比：期望接受长度与接受率、草稿长度的关系；什么时候值得拉长草稿
5. 草稿从哪来：独立小模型、同家族小型号；n-gram / prompt lookup（代码补全、改写类任务）；MTP 头；Medusa 多头；EAGLE 系列的特征级预测与树形草稿
6. 收益边界：batch 大时算力已经饱和、草稿模型占显存与带宽、与约束解码的相互作用（工具调用流量要实测）
7. 选型表：负载类型 → 推荐草稿
8. 速查表

## 参考材料

- Leviathan et al., 2022, Fast Inference from Transformers via Speculative Decoding
- Chen et al., 2023, Accelerating Large Language Model Decoding with Speculative Sampling
- Cai et al., 2024, Medusa；Li et al., 2024, EAGLE，及其后续版本
- vLLM 文档：speculative decoding
