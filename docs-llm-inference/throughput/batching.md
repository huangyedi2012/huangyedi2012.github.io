---
draft: true
sidebar_position: 2
title: 连续批处理与调度：chunked prefill、抢占与 P/D 分离
description: GPU 一次前向可以服务一批请求——静态批处理的浪费与迭代级调度的连续批处理（请求随到随进、完成即出）、prefill 与 decode 的相互干扰和 chunked prefill、显存不够时的抢占与换出、优先级与 SLO 感知调度，以及把 prefill 和 decode 拆到不同资源池的 P/D 分离及其 KV 传输代价
keywords: [连续批处理, continuous batching, in-flight batching, 静态批处理, chunked prefill, 调度, 抢占, preemption, swapping, 换出, P/D 分离, prefill-decode disaggregation, DistServe, Splitwise, Mooncake, Dynamo, 调度策略, SLO]
---

# 连续批处理与调度：chunked prefill、抢占与 P/D 分离

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同专题的《自回归推理：Prefill 与 Decode 两阶段》《推理性能与成本账》（规划中）。
- **要回答的问题**：一个请求生成完了，同批的其他请求要等它吗？一条长提示进来，正在解码的请求为什么会卡一下？显存满了先踢谁？把 prefill 和 decode 拆开部署什么时候划算？
- **与站内其他文章的分工**：KV 的复用与路由见《KV 复用》（规划中）；多卡切分见《推理并行》（规划中）。本篇讲单集群内的调度。

## 大纲（建议）

1. 静态批处理：凑齐一批、一起跑完、按最长的算——浪费在哪
2. 连续批处理：迭代级调度，每一步重新组批；请求的加入与退出
3. 干扰：prefill 挤占 decode 的时间片 → token 间延迟抖动；chunked prefill 把长预填充切块、与 decode 混合调度
4. 显存不够：抢占、换出、重计算的取舍
5. 调度策略：先来先服务、优先级、公平性、SLO 感知
6. P/D 分离：两类阶段的资源画像相反 → 分池部署；KV 从 prefill 节点传到 decode 节点的代价；适合与不适合的流量形态；再进一步把分词、视觉编码也拆成独立服务
7. 多副本：路由与负载均衡
8. 速查表

## 参考材料

- Yu et al., 2022, Orca（OSDI）；Agrawal et al., 2023, SARATHI；Agrawal et al., 2024, Sarathi-Serve
- Kwon et al., 2023（vLLM 的调度与抢占）
- Zhong et al., 2024, DistServe；Patel et al., 2024, Splitwise；Qin et al., 2024, Mooncake
- llm-d、NVIDIA Dynamo 文档；Cloudflare 关于 TEPD 拆分的博客（2026）
