---
slug: /open-source/autojev
sidebar_position: 5
title: AutoJev-27B
description: denis-pplx 的 AutoJev-27B：由自主 agent 完成研究→数据→训练→评测→部署全流程，全参 SFT + 标量温度，准确率 84.6% 超过 Jev 的 82.8%
keywords: [AutoJev, 自主 agent, 全参微调, SFT, Qwen3.8-27B, 温度校准]
---

# AutoJev-27B

> **开发方 · denis-pplx（独立开发者）**：个人开源项目，从研究、数据生成到训练、评测、部署的全流程由自主 agent 完成。

GitHub 用户 denis-pplx 的独立实现（"Independent implementation inspired by Jev"），特色是由**自主 agent 完成从研究、数据生成到训练、评测、部署的全流程**。代码 MIT；权重 Apache-2.0 但为 gated 仓库（需 `hf auth login`）。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.8-27B |
| 数据 | 73,000 条 unique 训练样本（精选语料未随仓库发布） |
| 方法 | **全参数 SFT**（非 LoRA），交叉熵损失；单张 H200，286 updates，发布 checkpoint 200 |
| 校准 | 单独拟合一个标量温度 |
| 结果 | 自建基准 acc **84.60%** / ECE 0.043 / Brier 0.220，超过 Jev（82.79% / 0.053 / 0.254） |
| 榜单 | 未上榜（截至 2026-12-12 数据） |

## 评测（README 自报）

| 模型 | Overall accuracy ↑ | ECE ↓ | Brier ↓ |
| --- | --- | --- | --- |
| Qwen3.8-27B（基座） | 69.83% | 0.0648 | 0.4083 |
| **AutoJev-27B** | **84.60%** | **0.0428** | **0.2203** |
| Jev（闭源参照） | 82.79% | 0.0527 | 0.2540 |

训练参数可通过 `bash configs/train.sh --help` 查看；运行需约 49 GiB BF16 显存。公开基准仅测文本决策。

:::note
该项目的准确率数字来自作者自建基准，基座本身已有 69.8%，对比 Jev 时注意基准口径差异。
:::

## 原文

- [autojev 仓库](https://github.com/denis-pplx/autojev)
