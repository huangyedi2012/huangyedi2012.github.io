---
sidebar_position: 0
slug: /
title: 基座模型
description: 主流大模型的版本演进路径与开源基座架构解读——每次更新补了什么、混合注意力与线性注意力怎么设计、部署工程要点
keywords: [Gemma 4, Qwen3.8, Qwen3.5, GPT, Claude, Gemini, DeepSeek, 基座模型, 版本演进, 混合注意力, Gated DeltaNet]
---

# 基座模型

这个主题回答两个问题：**主流大模型各自是怎么一步步演进过来的，每次更新补了什么**；以及**被微调最多的开源基座（Gemma 4、Qwen3.x）内部是怎么设计的**。

## 模型演进路径

按厂商梳理各家旗舰产品线的更新历史——每一代真正新增了什么能力，这条线一直在解决什么问题。开头有跨厂商总览与版本类型学（新一代 / 点版本 / 变体 / 产品层更新的区别）。

1. **[总览与跨厂商大事记](./model-lineage/overview.md)**——四种"更新"的区别、代际里程碑表、横向趋势
2. **[OpenAI：GPT 系列](./model-lineage/openai.md)**——GPT-4o → GPT-5.x → GPT-6 Astra，从对话到长任务 Agent
3. **[Anthropic：Claude 系列](./model-lineage/anthropic.md)**——Sonnet/Haiku/Opus 三档制、Claude 4.5 → Opus 5.5 与 Fable 顶配线
4. **[Google：Gemini 系列](./model-lineage/google.md)**——原生多模态先行者、3.x 的 Flash 高频迭代与 Gemini 4 元素命名
5. **[DeepSeek：V/R 系列](./model-lineage/deepseek.md)**——MoE+MLA、R1 推理冲击、DSA 稀疏注意力与 V4 百万上下文
6. **[阿里：Qwen 系列](./model-lineage/qwen.md)**——Qwen3 → 3.5 → 3.8，Gated DeltaNet 混合架构的开源普及者
7. **[Meta：Llama → Muse](./model-lineage/meta-llama.md)**——Llama 4 原生多模态之后，Llama 线终结与 Muse 家族接棒
8. **[xAI：Grok 系列](./model-lineage/xai-grok.md)**——Grok 3/4 的算力堆料路线与 4.x 高频点版本

## 架构解读

现代开源模型生态里，**Gemma 4** 与 **Qwen3.x** 是被微调和二次开发最多的两大家族。大量 2026 年的垂直应用模型——不管什么赛道——扒开应用层，骨干基本就是这两家。两家恰好代表了长序列架构演化的两条路线（**滑窗稀疏化** vs **线性注意力**），读懂一个就很容易读懂另一个。

1. **[Gemma 4 31B 架构](./architecture/gemma-4-31b.md)**——60 层混合注意力（10 global + 50 sliding-window）、head dim 512、logit softcap、部署工程坑
2. **[Qwen3.8-27B 与 Qwen3.5 系列](./architecture/qwen3-8-27b.md)**——48 Gated DeltaNet + 16 full attention 的线性注意力混合架构、MTP 多 token 预测、chat/base 差异

这些基座之上长出了大量垂直应用模型；实践侧的案例可参考[开源复现综述](/jev/open-source/overview)。
