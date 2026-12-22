---
slug: /gemma-4-31b
sidebar_position: 2
title: Gemma 4 31B 架构
description: Google 的开源旗舰基座深度解读：60 层混合注意力（10 global + 50 sliding-window）的布局与取舍、head dim 512、logit softcap、原生多模态与部署工程坑
keywords: [Gemma 4, Gemma 4 31B, 混合注意力, sliding-window, global attention, head dim 512, softcap, tied embeddings, 部署]
---

# Gemma 4 31B 架构

Gemma 4 是 Google 的开源模型家族，31B 是其中的稠密旗舰。这一代最大的架构变化是**混合注意力**：60 层里只有 10 层做全局注意力，其余 50 层用滑动窗口——长序列成本大幅下降，而全局理解能力靠少数几层保住。

| 项目 | 内容 |
| --- | --- |
| 开发者 | Google |
| 家族尺寸 | **E2B / E4B / 12B / 26B-A4B（稀疏）/ 31B（稠密旗舰）**，每档另有 `-it` 指令微调版 |
| 层数 | **60 层 decoder = 10 global attention + 50 sliding-window** |
| 注意力 | global 层 head dim 512；sliding-window 窗口 1,024 token |
| 输出端 | embedding 与输出层 tied；final logit softcap |
| 原生能力 | 多模态（视觉编码器）；默认序列 ≤32k，上下文可扩展至 256k 级 |
| 许可 | **Gemma 条款**（非 Apache，商用需自行确认） |

## 家族与版本

- 尺寸梯度覆盖端侧到旗舰：E2B/E4B 是"有效参数"命名的小型号，12B 中杯，**26B-A4B** 是 4B 激活的稀疏版，**31B** 是稠密旗舰；
- `-it` 后缀是指令微调（instruction-tuned）版本，多数下游微调从 `-it` 出发；
- 原生多模态：自带视觉编码器，图像输入与文本走同一序列。

## 60 层混合注意力：10 global + 50 sliding-window

60 层不是一种注意力，而是两种交替协作：

- **10 个 global 层**：head dim 512（远超常见的 128/256），每个 token 可以读它被允许读的**全部**上下文——负责"全局理解"，也是长序列下注意力算力与 KV 显存的主要来源；
- **50 个 sliding-window 层**：每个 token 只读最近 **1,024** 个 token（因果窗口），成本恒定——负责"局部细节"。

这样设计的效果：83% 的层（50/60）注意力成本都是常数，序列翻倍时大部分层零增长；昂贵的全局交互只发生在 10 层里。对需要读长文档、长会话的应用，这套布局能在单卡上跑到 32k 级序列。

### 因果 mask 是"可训练的选择"

注意一个重要事实：**global 层的因果 mask 是可以拿掉重新训练的**。一些下游模型在继续训练时把这 10 个 global 层改为双向注意力（sliding-window 层保持因果），让"编码器式"的全局理解与"滑窗因果"共存——配合足够的训练数据，能在理解类任务上拿到额外收益。双向化是这一代架构最流行的下游改造，没有之一。

## 输出端：tied embeddings 与 logit softcap

- **tied embeddings**：输入 embedding 与输出投影（LM head）共享同一份权重矩阵，省参数也省显存；
- **final logit softcap**：输出 logits 前的最后一步变换 $z \mapsto 30 \cdot \tanh(z/30)$——小数值几乎不变，大数值被平滑压向 ±30。tanh 单调所以排序不变；数值有界所以概率分布不会无限尖锐，极端 token 被压制，训练也更稳。

## 部署工程要点

- **显存**：31B bf16 权重约 62 GiB 起步；线性层换 FP8 后峰值显存可从 80 GB 降到约 60 GB；
- **vLLM 的 v_proj 坑**：10 个 global 层没有独立 v_proj（V 直接来自 k_proj 的输出）。给 k_proj 挂 LoRA 后，serving 侧必须把 k_proj 的 adapter 复制到 v_proj，否则训练与推理不一致；
- **head dim 512 没有现成 fused kernel**：FlashAttention 支持上限是 256，会回退到 memory-efficient attention，长请求时占掉一半 GPU 时间。要快就得自写 Triton/CuDNN kernel（有实现把 global attention 提速 1.8–2×）；
- **上下文扩展**：默认序列 32k，通过长度外推可到 256k 级（已有下游实现验证）。

## 许可与生态

Gemma 系权重受 **Gemma 使用条款**约束（不是 Apache-2.0），商用部署前需要自行核对条款。生态方面它是 2026 年最热门的微调基座之一：其 60 层结构简单、注意力布局对长文档友好，大量社区模型（从通用对话到各类垂直应用）都从 E4B 到 31B 各档出发训练。

与 Qwen3.8 的架构对比（线性注意力路线 vs 滑窗路线），见 [Qwen3.8-27B 与 Qwen3.5 系列](/models/qwen3-8-27b)。

## 原文

- Gemma 4 Technical Report（arXiv:2607.02770）
- 本页的双向化改造、kernel 与量化数据部分参考社区公开的下游微调项目技术报告与部署实测
