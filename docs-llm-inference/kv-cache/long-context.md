---
draft: true
sidebar_position: 5
title: 长上下文推理：二次方账、稀疏化与质量
description: 1M 上下文贵在哪——prefill 的二次方注意力与线性增长的 KV、chunked prefill 与稀疏注意力怎么降账、混合线性注意力层的推理收益、上下文越长质量未必越稳（lost in the middle）的实证，以及"上下文经济学"：长上下文、检索、压缩三者的取舍
keywords: [长上下文, long context, 1M 上下文, chunked prefill, 稀疏注意力, DSA, NSA, 线性注意力, lost in the middle, 上下文压缩, 上下文经济学, KV offload, prefill 优化, RAG vs 长上下文]
---

# 长上下文推理：二次方账、稀疏化与质量

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同专题的《自回归推理：Prefill 与 Decode 两阶段》《KV Cache 管理》（规划中）；[位置编码与 RoPE](/llm-basics/rope)（长度是怎么训练出来的）。
- **要回答的问题**：上下文翻 10 倍，prefill 时间和 KV 显存各涨多少？中间的内容模型真的看到了吗？全塞进去、先用检索挑、还是让模型压缩，怎么选？
- **与站内其他文章的分工**：位置编码侧怎么扩到 1M 见 [位置编码与 RoPE](/llm-basics/rope)；Agent 长任务的上下文管理见「Agent 开发」专题的《上下文工程》（规划中）。本篇讲推理的成本与质量。

## 大纲（建议）

1. 账：prefill 的注意力是 O(n²)、KV 显存是 O(n)；32K 到 1M 各涨多少
2. 降计算：chunked prefill、稀疏注意力（只选相关的 KV 块：DSA、NSA 一类）
3. 降显存：混合线性注意力层（多数层的 KV 不随长度增长）、KV offload 到主机内存
4. 质量：位置效应（lost in the middle）、有效上下文与标称上下文、"大海捞针"类测试的局限
5. 上下文经济学：长上下文 vs RAG vs 压缩摘要的成本与准确率对比框架
6. 多模态输入：一张图几千 token 对 prefill 的影响
7. 速查表

## 参考材料

- Liu et al., 2023, Lost in the Middle: How Language Models Use Long Contexts
- Agrawal et al., 2023, SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills
- DeepSeek-V3.2（2025）的 DSA；Native Sparse Attention（2025）
- Gemini 1.5（2024）技术报告中的长上下文评估
