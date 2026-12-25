---
draft: true
sidebar_position: 3
title: 推理性能与成本账：TTFT、吞吐与访存瓶颈
description: 推理引擎的三组指标（延迟、吞吐、成本）怎么定义怎么量；用带宽账估算解码速度上限、用 Roofline 解释 batch 为什么能涨吞吐、延迟与吞吐的权衡、SLO 与 goodput；给定 QPS 和输入输出长度估卡数与每百万 token 成本
keywords: [推理性能, TTFT, TPOT, ITL, 吞吐, tokens per second, 延迟, goodput, SLO, 带宽账, 成本估算, 容量规划, QPS, 每百万 token 成本, batch size, 延迟吞吐权衡, 压测]
---

# 推理性能与成本账：TTFT、吞吐与访存瓶颈

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同专题的《自回归推理：Prefill 与 Decode 两阶段》（规划中）；「LLM 基础」专题的《算力基础》（规划中）。
- **要回答的问题**：单卡 decode 的 tokens/s 上限怎么估？batch 从 1 加到 64，吞吐涨几倍、延迟涨多少？"每百万 token 成本"是怎么算出来的？给定 QPS 需要几张卡？
- **与站内其他文章的分工**：训练侧的 MFU 账见 [混合并行与工程实践](/llm-training/distributed-training/practice)。本篇只算推理的账；具体优化手段（批处理、量化、投机解码）留给后面各篇。

## 大纲（建议）

1. 指标定义：TTFT、TPOT、ITL、端到端延迟、单请求 tokens/s 与总吞吐、goodput
2. 带宽账：decode 上限 ≈ 显存带宽 ÷（权重字节 + KV 字节）；MoE 只算激活的专家
3. 算力账：prefill 的 FLOPs ≈ 2 × 参数量 × 输入长度；在一张数据中心 GPU 上的数字
4. batch 的作用：一次读权重服务多个 token，算术强度上升；何时撞上 KV 显存墙
5. 延迟与吞吐的权衡曲线；SLO 约束下的最大并发
6. 成本模型：GPU 小时价格 → 每百万 token 成本；输入与输出单价不对称的来由
7. 容量规划：QPS × 平均输入 / 输出长度 → 卡数；长上下文与思考 token 的影响
8. 怎么压测：固定长度与真实分布、p50 与 p99、预热与稳态
9. 速查表

## 参考材料

- vLLM、SGLang 的 benchmark 工具文档
- Agrawal et al., 2024, Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve
- Patel et al., 2024, Splitwise: Efficient generative LLM inference using phase splitting（goodput 的讨论）
- 各云厂商的 GPU 按需定价页
