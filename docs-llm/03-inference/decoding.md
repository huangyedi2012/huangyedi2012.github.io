---
sidebar_position: 1
title: 解码策略
description: Greedy、Sampling、Beam Search 与温度控制
---

# 解码策略

（示例文章，替换为你的正式内容）

## 常见策略

| 策略 | 说明 | 适用场景 |
| --- | --- | --- |
| Greedy | 每步取概率最高的 token | 确定性任务 |
| Top-k | 只在概率前 k 的 token 中采样 | 通用 |
| Top-p (nucleus) | 在累计概率 p 的最小集合中采样 | 通用 |
| Temperature | 控制分布尖锐程度 | 创造性 vs 稳定性 |

## 实践建议

- 代码/数学任务：`temperature` 调低（0~0.3）
- 创意写作：`temperature` 0.7~1.0 配合 `top-p` 0.9
- 需要可复现输出时固定 `seed` 并使用 greedy
