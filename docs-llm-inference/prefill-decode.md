---
draft: true
sidebar_position: 2
title: 自回归推理：Prefill 与 Decode 两阶段
description: 一次请求在引擎里经历了什么——prefill 把整段提示并行算完、decode 逐 token 生成；KV Cache 为什么能避免重复计算、显存怎么随长度增长，prefill 算力受限而 decode 访存受限的根本原因，以及 TTFT、TPOT、吞吐这些指标各自对应哪一段
keywords: [自回归推理, prefill, 预填充, decode, 解码阶段, KV Cache, TTFT, 首 token 延迟, TPOT, token 间延迟, ITL, 吞吐, memory-bound, 访存密集, compute-bound, 算力密集, 推理流程]
---

# 自回归推理：Prefill 与 Decode 两阶段

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[解码策略](./decoding.md)（每步输出 logits）、[Transformer 架构](/llm-basics/transformer)（KV cache 一词）。
- **要回答的问题**：第一个 token 为什么要等（TTFT），后面每个 token 反而快（TPOT）？KV Cache 里到底存了什么、存多少？为什么说 decode 访存受限、prefill 算力受限？
- **与站内其他文章的分工**：这是「LLM 推理」专题的地基篇。KV Cache 的管理与复用、性能与成本账在后面各篇展开；硬件侧的 Roofline 见「LLM 基础」专题的《算力基础》（规划中）。训练时只做一次全序列前向，见 [Transformer 架构](/llm-basics/transformer)。

## 大纲（建议）

1. 两种前向：训练 / prefill 的全序列并行，与 decode 的逐 token
2. KV Cache 的由来：因果 mask 保证历史的 K / V 不变，所以可以缓存复用；一步 decode 的计算量（约 2N）与读取量（全部权重 + 全部 KV）
3. 显存公式：2 × 层数 × KV 头数 × head_dim × 序列长 × 每元素字节数；配一组真实数字（GQA 与非 GQA 对比）
4. Prefill 的账：注意力的 O(n²) 加矩阵乘的 O(n)，算力受限；长提示首 token 慢的原因
5. Decode 的账：每个 token 读一遍全部权重，访存受限；GPU 利用率只有个位数的来由
6. 指标对应：TTFT 对应 prefill，TPOT / ITL 对应 decode，吞吐对应 batch
7. 引擎里的一次请求：分词 → 分配 KV 块 → prefill → 循环 decode → 遇到 EOS 停止
8. 速查表

## 参考材料

- Pope et al., 2023, Efficiently Scaling Transformer Inference
- Yu et al., 2022, Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI）——iteration-level scheduling 的出处
- vLLM、SGLang 文档里的推理流程说明
