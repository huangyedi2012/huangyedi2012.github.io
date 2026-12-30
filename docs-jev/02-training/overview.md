---
sidebar_position: 1
title: 训练原理综述
description: Jev 训练原理——RLCD 官方配方、第三方黑盒架构推断，以及开源复现实践与 RSI 自动化改进循环；主线是"校准"而非架构
keywords: [Jev, RLCD, 架构推断, RSI, 训练原理, 校准, 恰当评分规则]
---

# 训练原理综述

Jev 的竞争力不在架构，在**校准**。这一组按"配方 → 逆向 → 实践（含 RSI 工程方法）"递进：

| 文章 | 视角 | 核心内容 |
| --- | --- | --- |
| [Jev 是怎么训练出来的](./training-pipeline.md) | 官方配方 | RLCD（Reinforcement Learning for Calibrated Decisions）到底是什么：官方说法 vs 第三方推断、训练数据从哪来、为什么恰当评分规则是整件事的核心 |
| [架构推断](./jev-internals.md) | 第三方逆向 | 对 jev-1.13 的黑盒探测：不生成文本直接读概率、共享 state 前缀与隔离的问题分支、选项交互式读出、校准训练目标、可能稀疏的 MoE 骨干——附证据强度分级 |
| [开源复现实践](/jev/open-source/overview) | 实践对照 | 模型选型、Decision Index 榜单与 22 个开源方案的全景对照：四条训练路线（监督微调 / 校准混合 / 蒸馏 / RLCD，含 OmniJev / THX-02 / StartLux / H2O Lightning）+ 官方权重 d3、数据构造、评测纪律与常见坑；文末附 RSI 自我改进循环 |

**读法建议**：先读训练管道建立 RLCD 框架，再用架构推断对照（哪一步对应哪个组件）；想自己动手就直接跳到开源复现实践——它把上面两条原理落成了可复现的配方，其中 Karpo（榜单第一梯队）与 RSI-Jev（75 天 10 版）都靠 RSI 纪律登榜（方法见实践组末尾的[自我改进循环与研究自动化](/jev/open-source/rsi-loops)）；真要开工，就到独立的「训练实践」板块，按[训练计划](../03-project/overview.md)的阶段清单逐项推进。
