---
slug: /open-source/flexdm
sidebar_position: 1
title: FlexDM 与 FlexDM-LoRA
description: 纯推理方法 FlexDM 与自蒸馏 LoRA：CE + KL + Brier 混合损失、按选项数拟合温度公式、question-first 排布，MIT/CC BY-SA 4.0
keywords: [FlexDM, LoRA, 自蒸馏, Brier, 温度缩放, question-first, Gemma 4 31B, 推理优化]
---

# FlexDM 与 FlexDM-LoRA

> **开发方 · Hyunjae Cheon（천현재）**：KAIST 电气电子工程系 FlexML Lab 的硕士生，FlexDM 是其个人研究项目而非公司出品——也因此把失败实验与调参事故写得格外坦诚。

KAIST 的 Hyunjae Cheon（FlexML Lab）的两个方案：**FlexDM**（纯推理方法，不改权重）与 **FlexDM-LoRA**（v1.0/2.0/2.1，基座 gemma-4-31B-it 上的 adapter）。代码 MIT、adapter CC BY-SA 4.0。

| 项目 | 内容 |
| --- | --- |
| 基座 | google/gemma-4-31B-it |
| 方法 | FlexDM：推理排布优化；FlexDM-LoRA：CE + KL + Brier 混合损失的自蒸馏 |
| 校准 | 按选项数拟合温度 $T = 10.9757 - 1.7016 \ln n$（noul 为 10.732） |
| 结果 | FlexDM Full **67.56**；FlexDM-LoRA v2.1 Full **71.61**（new-domain 62.57 全场第 2） |
| 榜单 | FlexDM-LoRA v2.1 **=3** · Full 71.61 / Public 68.99；FlexDM 纯推理 =7 · Full 67.56 |

## FlexDM：纯推理的三板斧

不改权重，只改读法：

1. **question-first 排布**：问题放在 state 之前——公开样本 **+5.6**（55.45→61.03）；
2. **≤3,000 token 两次读**：超长输入分两段各读一次——**+1.79**；
3. vLLM 0.30 + FP8 block 量化 + prefix cache：FP8/bf16 top-1 一致率 98.98%；选项反转后 top-1 变化率 9.19%→7.21%。

无效方法清单（都试过、都变差）：低置信逆序重读（−0.57~−0.38）、全题两序平均（−0.58）、选项循环移位（−0.62~−0.25）。

## FlexDM-LoRA：自蒸馏 + 三项损失

$$
\mathcal{L} = \text{CE}(y, p_\theta) + 1.0\cdot D_{KL}(p_{\text{teacher}} \,\|\, p_\theta) + 0.3\cdot \text{Brier}(y, p_\theta)
$$

- **teacher 是冻结的基座模型自己**：多数题用基座以 FlexDM 读法的正序/逆序平均分布；计算/推理题用基座 thinking 模式的答案分布——把"思考的收益"蒸馏进单次前向；
- 数据：v1.0 90,007 题 → v2.0 115,249 → v2.1 **180,101**（与公开测试集严格去重，benchmark 官方 train split 仅占 1.6%）；
- LoRA：rank 64、7 个投影、dropout 0、lr 1e-4、1 epoch；v2.1 用 **rank 128 / 强度 s=0.7**（两个 seed 的 LoRA 拼接平均）；
- **校准**：不训温度，事后按选项数拟合 $T = 10.9757 - 1.7016\ln n$（Choice）、$T = 10.732$（Noul）；确认集 **ECE 0.123 → 0.030**。

## 值得记住的教训

- **LoRA 强度不是越大越好**：10K 题试训 s=1 时 +0.42，90K 题全量 s=1 时 **−0.66**（POP909 48.3→22.5）；降回 s=0.5 后 **+1.29**；
- **数据污染会制造"否"偏置**：v2.0 钓鱼判定相对 FlexDM **−15.2**，移除 spam/harmlessness 源的否定答案并补自写邮件后 v2.1 **+5.0**；
- thinking 蒸馏试训：未见过的 800 题 accuracy +4.1，计算题 +9.2；
- 工程坑：vLLM 下 Gemma 4 全局注意力 10 层无独立 v_proj，serving 副本需把 k_proj 的 LoRA 复制到 v_proj。

## 结果

- **FlexDM**：Full 67.56（same-skill 62.98 / new-domain 58.52）；延迟 median 108.6 ms；
- **FlexDM-LoRA v2.1**：Full **71.61**，new-domain **62.57 全场第 2**；公开指数 68.99（v1.0 65.47 → v2.0 66.49 → v2.1 68.99）；延迟 median 155 ms。

## 原文

- [FlexDM 博客](https://1000luca.github.io/blog/flexdm/)
- 代码：github.com/1000luca/FlexDM（MIT）；adapter：HF FlexDM-LoRA-v2.1（CC BY-SA 4.0）
