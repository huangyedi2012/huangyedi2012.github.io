---
slug: /open-source/laya
sidebar_position: 4
title: Laya
description: Convai Innovations 的 Laya：ModernBERT 级别的 RLCD 实现——对加噪 logits 做 REINFORCE，奖励是恰当评分规则；2×T4 即可训练，Apache-2.0
keywords: [Laya, RLCD, REINFORCE, GRPO, 恰当评分规则, ModernBERT, vega, 决策模型]
---

# Laya

> **开发方 · Convai Innovations**：印度喀拉拉邦的 AI 公司（Convai Innovations Pvt. Ltd.，Kerala Startup Mission 孵化），创始人/CEO Nandakishor Mukkunnoth，做隐私优先、可本地部署的 AI 产品。Laya 的前身是他 2025 年 3 月发表的非自回归决策模型论文——Jev 发布后，他把这套思路重做成了完全开源的 Laya。

Convai Innovations 的开源实现，名字来自"Embedding Space 实验室"的梗。它是**从零研究 RLCD 本身**的最佳材料：训练代码里能直接看到策略梯度循环。论文：*From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities*。Apache-2.0。

| 项目 | 内容 |
| --- | --- |
| 基座 | ModernBERT 家族（约 150M–421M，整体微调）；新引擎 vega 用冻结 reader（0.8B–27B 可换） |
| 数据 | 微调示例：`LocalLLaMA/typed-decisions`（1,200 样本 / 6,000 决策） |
| 方法 | RLCD：对加噪 logits 做 REINFORCE（GRPO 风格基线），奖励是恰当评分规则 |
| 校准 | 按（题型 × 选项数）分桶温度 + conformal prediction set + 弃权 |
| 结果 | laya-typed-decisions 准确率 **0.766**（超过 Jev 1.13 的 0.727 与 teacher ceiling 0.735），Brier 0.062 |
| 榜单 | Decision Index 0.4.1 **=62** · Full 9.21 / Public 6.19（395M encoder 与 31B 级同榜） |

## RLCD 怎么实现

`train.py` 里的 `rlcd_loss` 四步：

1. 在 **detach 后的 logits** 上（不对它求梯度）加零均值高斯噪声，标准差从 0.4 线性退火到 0.1，得到若干"扰动后的分布"；
2. 每个样本用**恰当评分规则**打分作奖励——对数分数 + 球面分数，Score 题加 RPS；
3. REINFORCE 更新，基线取组内均值（GRPO 风格）；
4. 外加一个软目标交叉熵作辅助。

同一文件里提供普通的 `soft-ce` 损失作对照。训练算力极低：Kaggle 的 2×T4 就能跑通（微调 notebook 约 4–6 分钟；README 的典型配置为 2×T4、4 epochs、约 3 万题、4–5 小时）。

## 校准与部署

- 按（题型 × 选项数）桶拟合温度；两个检查点出厂均过自信，held-out 重拟后 mean ECE **0.466 → 0.081**；
- `agent.fit` 路径：冻结特征上逐问题拟合 logistic head（凸问题唯一解），内部再留 1/4 数据重拟温度、conformal q-hat（预测集覆盖 90%）和 review line（precision 0.95）。

本地服务暴露与 Jev 相同的 `POST /v1/systemone` 请求和响应结构，现有 TypeSafe 客户端改一下 `base_url` 就能用：

```bash
pip install "laya[serve]"
LAYA_DEVICE=cuda LAYA_PRELOAD=1 laya-serve   # 监听 0.0.0.0:8000
```

作者自测的 p50 延迟是 32.8 毫秒。权重在 Hugging Face 的 [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya)。

## 结果亮点

- 流式学习（4B reader）：banking77 held-out 87.5%、ECE 0.028（Jev 1.14 出厂 79.4%、ECE 0.078）；
- Laya(routed) vs Jev：AG News 0.950 vs 0.910；ECE 0.081 vs 0.246；p50 延迟 32.8ms vs 236–276ms；
- 多语言：`laya-multilingual` 全 51 语言 macro 0.401（48/51 过 3× 随机）；
- 大词表对策：BANKING77（77 标签）用 tournament 方案 0.430→0.610，CLINC150 0.625→0.876。

## 原文

- [Laya 仓库](https://github.com/NandhaKishorM/laya)
- 微调 notebook：[laya_finetune_typed_decisions_2xT4_kaggle.ipynb](https://github.com/NandhaKishorM/laya/blob/main/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb)
- 微调插件：ms-swift 已接入（`--model_type laya`，`ce_rps`；双向编码器须 `--tuner_type full`）——[Decision 最佳实践](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md)
