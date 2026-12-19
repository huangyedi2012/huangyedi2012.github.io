---
sidebar_position: 2
title: Scaling Law
description: 模型规模、数据量与算力之间的经验规律
---

# Scaling Law

（示例文章，替换为你的正式内容）

Scaling Law 描述了模型性能随**参数量 N**、**数据量 D** 和**算力 C** 的幂律关系：

- Kaplan Scaling Law（OpenAI, 2020）
- Chinchilla Scaling Law（DeepMind, 2022）：在给定算力预算下，数据量应与参数量同比例增长

## 对训练实践的指导

1. 先用小模型拟合 scaling 曲线，再外推到大模型
2. Chinchilla 最优比例约为每参数 20 个 token
3. 推理成本敏感时，可以「过度训练」小模型（如 Llama 3 的 15T token）
