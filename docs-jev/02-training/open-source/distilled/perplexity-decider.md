---
slug: /open-source/perplexity-decider
sidebar_position: 3
title: Perplexity Decider
description: Perplexity 的 Decider 家族（v1.3）：Qwen3.8-27B 全参微调 + 255 行 readout、非因果 full-attention，flash 版从 27B 蒸馏；权重 gated，训练细节未完整公开
keywords: [Perplexity Decider, pplx-decider, Qwen3.8-27B, 蒸馏, readout, tasksource, gated]
---

# Perplexity Decider

> **开发方 · Perplexity AI**：旧金山的 AI 搜索公司，以答案引擎闻名；Decider 是其官方开源的决策模型家族（Apache-2.0，权重 gated），面向 agent 路由、分类这类内部高频判断。

Perplexity AI 的 Decider 决策模型家族，受 Jev 的"共享 state + 带选项问题"协议启发。这里整理自官方 HuggingFace README（官方博客页面在抓取时被反爬拦截，训练损失的细节未完整公开）。

| 项目 | 内容 |
| --- | --- |
| 基座 | pplx-decider-v1.3：**Qwen3.8-27B**（全参微调，约 49 GiB BF16）；flash-v1.3：Qwen3.5-4B |
| 数据 | 致谢声明"很大一部分增益来自 **tasksource** 数据"（Sileo 2024） |
| 方法 | 全参微调 + 独立 readout；**flash 版明确标注从 27B 蒸馏** |
| 校准 | held-out 校准数据上拟合的**单一温度**（`decision_config.json`） |
| 结果 | 博客评测数字未能获取；v1.3 新增 Locate 能力，Apache-2.0（gated） |
| 榜单 | v1.3（27B）**=7** · Full 67.67 / Public 69.72；flash =19 · Full 55.14 |

## 架构（README 可见部分）

- backbone + 独立 readout：`readout.safetensors` 是 **[255, hidden_size] 决策头**（非全词表 lm_head），在每个问题的 `<|fim_suffix|>` marker 处读出；
- **full-attention 层为 noncausal**（linear-attention 层保持因果）——默认 causal 推理**无法复现**该 checkpoint，协议名 `joint-chunked-readout-v1`；
- 训练序列最长 **30,720 tokens**；图像按 max_pixels 1.6MP 训练与评测。

## 校准与部署建议

`decision_config.json` 存在 held-out 校准数据上拟合的单一温度，`decide` 先除温度再对每题有效选项 softmax。官方建议：**依赖概率值的应用应再用自己的流量做一次校准**。

## 获取

权重标 Apache-2.0，但 HF 仓库为 **gated**（需 token 认证后下载）：`perplexity-ai/pplx-decider-v1.3`、`pplx-decider-flash-v1.3`。

## 原文

- [Perplexity Decider 博客](https://www.perplexity.ai/hub/blog/perplexity-decider)（含训练与评测细节，未能抓取全文）
- [pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3)
