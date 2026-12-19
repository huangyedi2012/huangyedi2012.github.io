---
sidebar_position: 1
title: Transformer 架构
description: LLM 的基石——Transformer 架构详解
---

# Transformer 架构

（示例文章，替换为你的正式内容）

Transformer 是几乎所有现代 LLM 的基础架构，核心思想是**自注意力机制（Self-Attention）**：

```text
Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
```

## 关键组件

- **Multi-Head Attention**：多头注意力，让模型从不同的表示子空间学习
- **Feed-Forward Network**：逐位置的前馈网络，通常占参数量大头
- **Layer Normalization**：现代 LLM 多使用 RMSNorm + Pre-Norm
- **位置编码**：RoPE（旋转位置编码）已成为主流方案

## 延伸阅读

- 《Attention Is All You Need》(2017)
- LLaMA / Qwen / DeepSeek 等开源模型的技术报告
