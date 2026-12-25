---
draft: true
sidebar_position: 1
title: 显存与 KV Cache 综述
description: KV Cache 是推理显存的大头——怎么管（分页、量化、淘汰）、怎么复用（前缀缓存与分级存储）、注意力算子怎么配合（FlashAttention / PagedAttention / Flash-Decoding）、长上下文下的二次方账与质量；四篇的地图
keywords: [KV Cache, 显存, PagedAttention, 前缀缓存, FlashAttention, 长上下文, 综述, 阅读路线]
---

# 显存与 KV Cache 综述

:::note[🚧 占位页 · 规划中 · 分类综述]
本页建议等本分类的文章写完后再写。动笔时删掉顶部的 `draft: true` 和本块；发布时在 `_category_.json` 里补 `"link": {"type": "doc", "id": "kv-cache/overview"}`，侧边栏的分类名才可点击。
:::

## 定位

- **前置**：同专题的《自回归推理：Prefill 与 Decode 两阶段》《推理性能与成本账》（规划中）。
- **这一组回答**：KV Cache 为什么是推理系统的"一等公民"——它决定了并发上限、首 token 延迟和多轮对话的成本。四篇分别讲：怎么存不浪费、怎么复用不重算、算子怎么配合、长了以后怎么办。
- **写作方式**：仿 [后训练综述](/llm-training/fine-tuning/overview)——一张"手段 → 省什么 → 代价"对照表 + 阅读路线。

## 收录文章（规划中）

1. **KV Cache 管理：分页、量化与淘汰**——PagedAttention、抢占与换出、KV 低比特存储、token 淘汰
2. **KV 复用：前缀缓存、Prompt Caching 与分级存储**——命中条件、缓存感知路由、HBM / 主存 / 远端的层级
3. **高效注意力算子：FlashAttention 与 Flash-Decoding**——不写出 n × n 矩阵、分页 KV 的算子、decode 的并行度
4. **长上下文推理：二次方账、稀疏化与质量**——1M 上下文贵在哪、怎么降、质量稳不稳

## 参考材料

- 2026 年两篇综述：From Tensor Buffer to Distributed Memory Hierarchy（KV Cache Management for LLM Serving）；I/o for LLM Inference: a survey of storage and memory bottlenecks
