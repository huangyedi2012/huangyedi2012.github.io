---
draft: true
sidebar_position: 5
title: 推理框架与部署选型：vLLM、SGLang、TensorRT-LLM 与 llama.cpp
description: 开源推理引擎各自的定位与强项——vLLM（PagedAttention 起家、生态最广）、SGLang（RadixAttention、结构化编程）、TensorRT-LLM（NVIDIA 的深度优化）、llama.cpp / MLX（CPU 与端侧）、云厂商托管推理；OpenAI 兼容 API、量化格式与硬件支持矩阵、多模态部署要点、可观测指标与压测方法，以及一张"场景 → 引擎"的选型表
keywords: [推理框架, 推理引擎, vLLM, SGLang, TensorRT-LLM, llama.cpp, MLX, OpenAI 兼容 API, 模型部署, 推理服务, 端侧推理, 本地部署, 托管推理, 选型, Dynamo]
---

# 推理框架与部署选型：vLLM、SGLang、TensorRT-LLM 与 llama.cpp

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同专题的前三类（KV、量化、吞吐与并行）——本篇是收尾：选引擎，本质是选一组已经实现好的优化。
- **要回答的问题**：起一个 8B 模型服务该用哪个框架？哪个框架支持我手上的量化格式？在笔记本上跑 30B 的 MoE 现实吗？"OpenAI 兼容接口"意味着什么？
- **与站内其他文章的分工**：单项技术的原理见前面各篇；本篇只做横向对比与落地清单。信息时效强，成文时在开头加"信息时效"说明（参考 [Jev 模型](/jev/) 首页的做法）。

## 大纲（建议）

1. 全景：云侧引擎、端侧运行时、托管 API 三种形态
2. vLLM：PagedAttention 起家；OpenAI 兼容服务、前缀缓存、投机解码、多 LoRA
3. SGLang：RadixAttention 前缀复用、结构化输出；与 vLLM 的对比
4. TensorRT-LLM 与 NVIDIA 栈：算子级优化、量化方案最全、上手成本；Dynamo
5. llama.cpp、MLX、ONNX Runtime：GGUF、CPU 与统一内存；MoE 的专家卸载让大模型在笔记本上可跑
6. 托管推理：各家 API 与自建的成本、运维权衡
7. 部署清单：模型格式与量化、并行配置、KV 池大小与 max-model-len、多模态模型的视觉编码器显存
8. 上线后看什么：TTFT、ITL、吞吐、缓存命中率、队列长度；压测方法
9. 选型表

## 参考材料

- vLLM、SGLang、TensorRT-LLM、llama.cpp 的官方文档
- Kwon et al., 2023（vLLM）；Zheng et al., 2024（SGLang）
- Red Hat Developer 关于分布式推理部署模式的系列文章（2026）
