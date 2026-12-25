---
draft: true
sidebar_position: 1
title: 量化专题综述
description: 用更少的比特存权重、KV 与激活——原理（数值格式、缩放、粒度）、权重量化方案（GPTQ / AWQ / GGUF / FP8）、KV 与激活量化（FP8 Attention、W8A8）三篇的地图，外加一张"显存预算 → 精度档位"的选型入口
keywords: [量化, quantization, 权重量化, KV 量化, 激活量化, 综述, 阅读路线, 选型]
---

# 量化专题综述

:::note[🚧 占位页 · 规划中 · 分类综述]
本页建议等本分类的文章写完后再写。动笔时删掉顶部的 `draft: true` 和本块；发布时在 `_category_.json` 里补 `"link": {"type": "doc", "id": "quantization/overview"}`，侧边栏的分类名才可点击。
:::

## 定位

- **前置**：「LLM 基础」专题的《算力基础》（规划中）——不同精度的峰值与带宽。
- **这一组回答**：量化为什么是性价比最高的推理优化；三个量化对象（权重、KV、激活）各解决什么瓶颈；读到 Q4_K_M、W4A16、FP8 这些记号时知道在说什么。
- **写作方式**：仿 [后训练综述](/llm-training/fine-tuning/overview)。

## 收录文章（规划中）

1. **量化原理：数值格式、缩放因子与粒度**——线性量化公式、校准、per-channel / per-group、离群值
2. **权重量化方案：GPTQ、AWQ、GGUF 与 FP8**——四大主流方案的做法与取舍、质量怎么评、选哪一档
3. **KV Cache 与激活量化：FP8 Attention 与 W8A8**——K 与 V 的差别、SmoothQuant、组合策略
