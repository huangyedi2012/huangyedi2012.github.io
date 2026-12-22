---
slug: /open-source/autotrust-decider-mini-9b
sidebar_position: 4
title: JEV-9B（AutoTrust）
description: AutoTrust 的 JEV-9B：把 Jev 1.13 输出分布当老师的知识蒸馏，KL + RPS 损失，40.2M 可训练参数（0.5%），单张 B200 约 3 小时，Apache-2.0
keywords: [JEV-9B, AutoTrust, 蒸馏, KL 散度, RPS, 软标签, Qwen3.5-9B, 决策头]
---

# JEV-9B（AutoTrust）

> **开发方 · AutoTrust AI Lab**：Hugging Face 上专注 System One 决策模型的开源组织（3,000+ 关注者），沿 JEV-9B → JEV-27B → JEV-35B 一路迭代。

AutoTrust AI Lab 的蒸馏方案：把闭源 Jev 1.13 的**完整输出分布**当老师。权重 Apache-2.0 公开（含 LoRA adapter、决策头、校准参数），后续有 JEV-27B（基座 Qwen3.8-27B）。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.5-9B（冻结，语言权重与基座 bit-identical） |
| 数据 | `jev-distill-corpus-v3`：740,957 行，其中 498,010 行为 Jev 1.13 真实输出分布 |
| 损失 | KL(teacher‖student) + 0.5 × RPS（Score 题） |
| 校准 | per-kind 温度，L-BFGS 拟合结果 ≈ 1.00（几乎无需校正） |
| 结果 | 与老师分布 KL **≈0.019**；Choice 首选一致率 **90.2%**；ECE **0.0007** |
| 榜单 | JEV-9B **=32** · Full 42.15 / Public 43.28；同项目 JEV-27B v1.1 **=7** · Full 67.95 |

## 训练数据

三路数据流：

- `yuri_v3`：**498,010 行**，Jev 1.13 的完整输出分布（经 OpenRouter 采集）作软标签；
- `openjev_v2`：94,801 行，OpenJev 的程序化 ground-truth 标签（CC0）；
- `yuri_v1`：148,154 行占位标签，训练中降权 ×0.05、不参与温度拟合。

30% 的 Choice 样例做**选项顺序置换增强**（标签同步置换）。

## 方法：Blocks of Experts

- **System 1 可训练块**：LoRA r=16/α=32（40.1M 参数）+ 24-slot 决策头（98k，从 `lm_head` 行初始化）——合计 **40.2M，占 0.5%**；noul→slot 0–1、score→2–7、choice→8–23，非激活 slot 掩码，单次 prefill 无解码；
- **System 2 块**：原 `lm_head` 不训练——通用能力完整保留；
- **损失**：$\text{KL}(\text{target} \,\|\, \text{model}) + 0.5 \times \text{RPS}$（RPS 只用于 Score）；
- 训练：4,750 步 ≈ 0.93 epoch ≈ 608k rows；1×B200 约 **3 GPU 小时**。

## 校准

per-kind 标量温度，在校准 split（10,954 行）上用 L-BFGS 拟合：noul 1.002 / choice 0.984 / score 1.012——都约等于 1，说明**校准是跟着老师的分布一起学来的**。

## 结果

- 与老师分布的平均 KL **≈0.019**；Choice 首选答案一致率 **90.2%**（decisive 样本 95.4%）；
- ECE **0.0007**（15 bins）；noul AUROC 0.994；score MAE 0.103；
- 独立人工标注 benchmark 上达老师的 **90%**（0.694 vs 0.769）——**学生学得再像，也越不过老师**；
- System 2 无退化：HumanEval pass@1 70.7%，与基座 164 个 completion 逐字节一致；
- 速度：单决策中位 ≈90ms（B200），batch 128 时 2.5ms/决策。

:::note[蒸馏的代价]
需要大量调用闭源 API 采集分布（请自行确认服务条款）；老师升级后学生不会自动跟上；对未见任务族的 KL 升到 0.234。
:::

## 原文

- [JEV-9B 模型卡](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B)
