---
sidebar_position: 1
title: 预训练
description: 从海量无标注语料到基座模型
---

# 预训练

（示例文章，替换为你的正式内容）

预训练的目标是在海量语料上做下一个词预测（Next Token Prediction），得到基座模型（Base Model）。

## 数据流水线

1. **采集**：网页、代码、书籍、论文等
2. **清洗**：去重（MinHash）、质量过滤、毒性过滤
3. **配比**：不同来源数据的混合比例（data mixture）
4. **课程**：预训练中后期提升高质量数据占比

## 分布式训练

- 数据并行（DP）/ 张量并行（TP）/ 流水线并行（PP）/ 专家并行（EP）
- ZeRO / FSDP 优化显存占用
- Mixed Precision（BF16）与 Flash Attention
