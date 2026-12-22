---
slug: /open-source/nimble
sidebar_position: 2
title: Nimble
description: Bespoke Labs 的 Nimble：对比式数据构造（contrastive data curation）——2,676 对只差一个关键事实的样本，配小数据 LoRA + 温度拟合
keywords: [Nimble, Bespoke, contrastive data curation, 对比数据, LoRA, 温度拟合, 决策模型]
---

# Nimble

> **开发方 · Bespoke Labs**：加州 Mountain View 的数据研究实验室，联合创始人 CEO Mahesh Sathiamoorthy 来自 Google DeepMind，CSO Alex Dimakis 是 UC Berkeley 教授，2026 年 7 月融资 4,000 万美元；代表作包括事实核查模型 Bespoke-MiniCheck、开源推理数据集 OpenThoughts 与 Terminal-Bench 评测。Nimble 由其团队发布。

Bespoke Labs 的 Bespoke-Nimble-9B，灵感源自 Bespoke-MiniCheck 与 Jev，但**明确声明未从 Jev 蒸馏**。它的价值在数据构造方法：用极少量"对比对"教模型抓住决定性细节。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.5-9B（LoRA r=16，lr 5e-5，1 epoch，BF16） |
| 数据 | 2,676 条训练对比对 + 324 条冻结评测，全部合成、模型核查、无人工复核 |
| 损失 | 候选 logits 上的交叉熵（硬标签） |
| 校准 | 单温度 T=2.179（log loss 选、Brier 验） |
| 结果 | 324 例一致率 **90.12%**（Jev 93.21%、未调优 27B 84.88%）；DI v4.1 总分 70.0 |
| 榜单 | v4.1 Max（27B）**=5** · Full 70.03 / Public 72.74；9B v3 =23 · Full 51.06 |

## 对比式数据构造（contrastive data curation）

每对样本几乎一样，只改一处相关事实（**≤8 个词**），而这个改动正好翻转正确答案（签名者 Mira→Noah，退款授权 true→false）。四步管线：

1. 从 schema/policy 检查决策规则能产生不同答案；
2. 构造**双证据句对**（两句都必需），改 focus fact 使标签翻转；
3. 用独立模型核查事实一致性、政策一致性、文本不泄露答案；**轮删证据句**验证删任一句后答案不可知；
4. 用代码施规则生成标签，只保留全部检查通过且两标签不同的对。

覆盖 10 个主题域；Choice 856 / Noul 888 / Score 932。

## 训练与校准

- LoRA rank 16、lr 5e-5、effective batch 8、seed 17、1 epoch；prompt 上限 2,048 tokens；调参在 L40S、最终拟合在 H100；
- 温度拟合有预登记准则：两个互异来源各 300 例，第一组按**最低 log loss** 选温度，第二组验证（log loss 下降且 Brier 不升）；拟出 T=2.179，ECE 0.128→0.066；
- 副作用：64 道 rating 题 ECE 反升 0.105→0.177——**单一全局温度不是免费的**。

## 结果

- 324 held-out 一致率：Gemma-270M 28.7% → Qwen3.5-9B 66.4% → Qwen3.8-27B 84.9% → **Nimble-9B 90.1%** → Jev 93.2%；
- Decision Index：v4-max 公共套件 **68.46** 第一（Jev 1.13 = 57.96）；v4.1 总分 70.0；
- 延迟（H100）：中位 106.0 ms/例（Jev API 246.7）。

## 原文

- [Nimble 仓库](https://github.com/bespokelabsai/nimble)
