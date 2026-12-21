---
slug: /open-source/strands-decider-v2
sidebar_position: 1
title: Strands Decider v2
description: AWS Strands 团队的 Strands Decider v2：17.5M 样本 answer-only CE，LoRA r=64 适配每个 routed expert，3-seed 权重平均 + 温度校准，Apache-2.0
keywords: [Strands Decider, AWS, Gemma 4, LoRA, token readout, prefix-bidirectional, 校准温度, 路由]
---

# Strands Decider v2

> **开发方 · AWS Strands Agents 团队**：Strands Agents 是 AWS 于 2025 年开源的 agent SDK（Apache-2.0，Python/TypeScript/Rust），Amazon Q Developer、AWS Glue 等 AWS 内部团队已在生产使用；Decider v2 是该团队为 agent 工作流配套的决策模型家族。

AWS Strands 团队 2026-11-23 发布的 5 个 system one 模型（E2B / E4B / 12B / 26B-A4B / 31B，基座全部为 **Gemma 4**）。**Apache-2.0**，权重、训练配方与评测代码均公开。

| 项目 | 内容 |
| --- | --- |
| 基座 | Gemma 4：E2B / E4B / 12B / 26B-A4B / 31B |
| 数据 | **17.48M** decision examples（v1 仅 136k），1 epoch |
| 损失 | answer-only 交叉熵（比 v1 的 CE+蒸馏+KL 正则更简单） |
| 校准 | 3 个随机 seed 权重平均 + held-out 拟合温度（打包进 checkpoint） |
| 结果 | 6 个公开 text 基准平均 **82.1**（31B）；ECE **0.027**（v1 为 0.062） |
| 榜单 | Decision Index 0.4.1 **=3** · Full 72.12 / Public 71.45 |

## 训练数据

17.48M 样本，三类来源：

1. 开放许可的人工标注数据集；
2. 按任务描述生成的合成样本（非 benchmark 原题）；
3. 程序化计算答案的问题。

针对 agent traces 等长输入做了定制。

## 方法

- **LoRA rank 64（α 128）**，在 26B-A4B 上适配**每一个 routed expert**（v1 为 rank 16）；
- 架构：去掉 v1 的 pointer head，改为 **token readout**——255 行层，从 LM head 的选项 token（A, B, C…）行初始化并与模型一同训练，其余 LM head 丢弃；
- **prefix-bidirectional attention**：共享 state 编码一次、双向注意力；
- **校准**：每个尺寸平均 3 个不同随机 seed 的权重，再在 held-out 上拟合 calibration temperature，打包进发布 checkpoint。

## 结果

- 6 个公开 text 基准平均：v2 31B **82.1**（v1 26B-A4B 70.0）；E4B 74.4（v1 62.7）；image 90.1、video 70.2；
- **ECE 0.027**（31B）；
- 路由应用：AutoMix 场景回收 Llama-2-70B 增益的 **94%–99%**；Claude Haiku/Sonnet 5.5 路由达 Sonnet 单独的 94% 任务量、44% 成本；LLMRouterBench 上 DeepSeek V3 ↔ Gemini 2.5 Pro 达 Gemini 准确率的 88%、成本 18%。

## 原文

- [Introducing Strands Decider v2](https://strandsagents.com/blog/introducing-strands-decider-v2/)
- 权重：HF StrandsAgents；代码与配方：github.com/strands-labs/strands-decider
