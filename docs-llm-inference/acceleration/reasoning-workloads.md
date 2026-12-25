---
draft: true
sidebar_position: 4
title: 推理模型与并行采样：思考 token 的推理账
description: 思考常开之后输出 token 数成倍上涨——思考预算与 effort 档位在引擎侧是什么、思考块要不要回传与缓存、工具调用之间思考块的保留规则、并行采样（best-of-N、self-consistency）如何共享前缀 KV、提前终止与草稿筛选；这类负载的成本结构与普通对话完全不同
keywords: [推理模型, 思考 token, 思考预算, reasoning effort, interleaved thinking, 交错思考, 并行采样, best-of-N, self-consistency, 共享前缀, 提前终止, 推理成本, thinking budget]
---

# 推理模型与并行采样：思考 token 的推理账

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[解码策略](../decoding.md)；「LLM 基础」专题的《思维链与推理模型：测试时计算》（规划中）。
- **要回答的问题**：输出 500 个可见 token、思考 3000 个 token，账单按哪个算、延迟按哪个算？effort 档位在引擎里改的是什么？多轮工具调用时上一轮的思考块为什么要原样传回？并行采 64 条怎么少算前缀？
- **与站内其他文章的分工**：思维链、self-consistency"为什么有效"在基础专题；本篇只算推理侧的账与机制。

## 大纲（建议）

1. 负载画像：输出长度分布右移、输入输出比倒挂、每 token 的成本结构
2. 思考预算与 effort：最大思考 token 数、提前结束思考的信号；预算与正确率的关系
3. 思考块的处理：隐藏或展示、摘要化；跨轮与工具调用之间为什么要保留原样的思考 token
4. 并行采样：同一提示采多条 → 共享 prefill 与前缀 KV（写时复制）；树形草稿筛选
5. 提前终止：判定器提前停、长度惩罚
6. 对 KV 复用的影响：思考 token 进不进缓存、多轮对话里旧思考的处理
7. 成本优化清单
8. 速查表

## 参考材料

- OpenAI、Anthropic、Google 关于 reasoning effort、thinking budget、interleaved thinking 的文档
- Snell et al., 2024（测试时计算）；Muennighoff et al., 2025（s1，预算控制）
- vLLM 关于多采样与前缀共享的文档
