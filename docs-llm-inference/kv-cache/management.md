---
draft: true
sidebar_position: 2
title: KV Cache 管理：分页、量化与淘汰
description: KV Cache 怎么存才不浪费——按最大长度预留带来的内部碎片与 PagedAttention 的分页思路、块表与共享、显存不够时的抢占与换出、KV 量化到 FP8 / INT4 的精度考虑（K 的离群通道）、超长序列下的 token 淘汰（H2O、SnapKV、StreamingLLM 的 attention sink）各自的依据与风险
keywords: [KV Cache, PagedAttention, vLLM, 分页, 内存碎片, block table, 块表, 抢占, 换出, KV 量化, KIVI, KV 淘汰, H2O, SnapKV, StreamingLLM, attention sink, 显存管理]
---

# KV Cache 管理：分页、量化与淘汰

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同专题的《自回归推理：Prefill 与 Decode 两阶段》（规划中）。
- **要回答的问题**：按最大长度预留 KV 为什么会浪费六到八成显存？分页怎么做、显存不够时先踢谁？KV 压到 4-bit 时 K 和 V 的处理为什么不一样？淘汰掉的 KV 还找得回来吗？
- **与站内其他文章的分工**：GQA / MLA 从架构侧缩小 KV 的原理见「LLM 基础」专题的《注意力的省法》（规划中）；量化的一般数学见同专题《量化原理》（规划中）；KV 跨请求复用见《KV 复用》（规划中）。本篇讲引擎内部的存储与回收。
- **发布后顺手改**：[解码策略](../decoding.md) 末段"都是本栏目后续文章的主题"一句，届时改成指向本篇与《连续批处理与调度》的链接。

## 大纲（建议）

1. 浪费从哪来：按 max_len 预分配、内部碎片、请求长短不一
2. PagedAttention：KV 切成固定大小的块，块表做逻辑到物理的映射；按需分配、几乎没有碎片
3. 共享与复制：多个采样序列共享前缀块（写时复制）
4. 显存不够：抢占、换出到主机内存、重计算的取舍
5. 压缩的两条路：低比特存储（FP8 / INT4，按通道保留 K 的离群值）与 token 淘汰（H2O 的 heavy hitter、SnapKV 的观察窗口、StreamingLLM 的 sink + 局部窗口）
6. 怎么选：质量损失、实现复杂度、适用场景
7. 常见坑

## 参考材料

- Kwon et al., 2023, Efficient Memory Management for Large Language Model Serving with PagedAttention
- Liu et al., 2024, KIVI: A Tuning-Free Asymmetric 8bit KV Cache Quantization
- Zhang et al., 2023, H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models
- Li et al., 2024, SnapKV；Xiao et al., 2023, Efficient Streaming Language Models with Attention Sinks
- vLLM 文档：KV cache quantization、preemption 与 swapping
