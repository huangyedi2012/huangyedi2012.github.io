---
draft: true
sidebar_position: 3
title: KV 复用：前缀缓存、Prompt Caching 与分级存储
description: 同一段前缀算过一次就别再算——前缀缓存的命中条件与索引（块哈希 / 基数树）、多轮对话与共享系统提示的复用、缓存感知路由（把请求送到已有热前缀的副本）、HBM / 主存 / 远端存储的分级 KV 层级，以及 API 上"缓存读打折"背后的经济学
keywords: [前缀缓存, prefix caching, prompt caching, KV 复用, RadixAttention, SGLang, 缓存感知路由, cache-aware routing, KV 分级存储, LMCache, Mooncake, 缓存命中率, 多轮对话, llm-d]
---

# KV 复用：前缀缓存、Prompt Caching 与分级存储

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同专题的《自回归推理：Prefill 与 Decode 两阶段》（规划中）。
- **要回答的问题**：多轮对话的第二轮为什么快很多？缓存命中的条件是什么，前面改一个字会怎样？系统提示该放前面还是后面？缓存大了显存放不下怎么办？API 的"缓存读一折"是怎么做到的？
- **与站内其他文章的分工**：应用层怎么设计提示词提高命中率（稳定前缀、变量放后面）是「Agent 开发」专题的《上下文工程》《成本与延迟优化》（规划中）。本篇讲系统机制。

## 大纲（建议）

1. 复用的条件：因果注意力下，相同前缀的 KV 与后文无关
2. 块级前缀缓存：按块哈希 / 基数树（RadixAttention）索引；命中、部分命中与驱逐
3. 谁受益：多轮对话、共享的系统提示与 few-shot、Agent 里重复的工具定义、并行采样
4. 缓存感知路由：把新请求路由到已有热前缀的副本；会话亲和与内容寻址
5. 分级存储：HBM → 主存 → 远端 / NVMe；LMCache、Mooncake 一类共享 KV 池
6. API 侧的 Prompt Caching：命中规则、计费口径
7. 怎么提高命中率：稳定前缀、别把时间戳和随机 ID 放开头、动态内容后置
8. 速查表

## 参考材料

- Zheng et al., 2024, SGLang: Efficient Execution of Structured Language Model Programs（RadixAttention）
- Qin et al., 2024, Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving
- vLLM 文档：automatic prefix caching；llm-d、LMCache 文档
- 2026 年两篇综述：From Tensor Buffer to Distributed Memory Hierarchy（KV Cache Management Survey）；I/o for LLM Inference（storage and memory bottlenecks survey）
- 各厂商 Prompt Caching 的官方文档
