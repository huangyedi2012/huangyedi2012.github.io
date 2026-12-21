---
slug: /open-source/kev
sidebar_position: 4
title: Kev
description: Jared Palmer 的 Kev：0.8B–27B 全家桶，LoRA + pointer head + 温度校准，训练/微调/评测/部署全流程开源，是最容易动手改造的一份配方
keywords: [Kev, Jared Palmer, pointer head, LoRA, 微调, decision-v7, 温度校准, Apache-2.0]
---

# Kev

> **开发方 · Jared Palmer（个人项目）**：前端与 AI 工程界的知名开源人物——Formik 作者、Turborepo 创始人（2021 年被 Vercel 收购）、Vercel 前 VP of AI（期间创造了 v0 与 AI SDK）、GitHub 前 SVP，现任 Cognition（Devin 母公司）VP of Engineering；Kev 由他个人发布维护，训练过程大量借助 Devin（"Built with Devin"）。

"Small Jev-like decision models you can train and run yourself"——Jared Palmer 的开源全家桶（0.8B / 4B / 9B / 27B），架构基于 Archer Hume 的架构推断，API 兼容 TypeSafe System One，**明确声明未使用任何 Jev 输出训练**。全部 Apache-2.0。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.5（0.8B / 4B / 9B，LoRA r=16）；27B 为 Qwen3.8-27B **全量微调** |
| 数据 | 共享基础集 `decision-v7`（1 万条公开数据 + 896 条生成策略样例 + 1,680 条规则样例） |
| 损失 | 各问题选项上的交叉熵（带 soft targets 时用 soft targets） |
| 校准 | 每个检查点拟合一个温度（最小化 NLL；温度不改变 argmax） |
| 结果 | 27B transfer-v4 locked test **0.889**（Jev 0.857）；4B 微调单张 H100 约 56 分钟 |
| 榜单 | 27B **=15**（同组含 Jev 1.13 参照）· Full 59.56 / Public 56.69；9B v2 =33 · Full 40.91 |

## 架构

prefill-only + **pointer head**：把每个选项的 `</opt>` 隐状态与问题的 `<decide>` 隐状态打分后 softmax。27B 是 64 层混合架构（48 Gated DeltaNet + 16 full attention）。各型号出厂温度：0.8B T=2.35 / 4B T=2.41 / 9B T=2.19 / 27B T=1.32。

## 数据管线

- 基础集 `decision-v7`：10 个公开分类数据集各 1,000 条 + 896 条生成 policy minimal pairs（9 个模板族）+ 1,680 条来自 60 个随机生成 rule 结构——**标签由代码计算**；
- 进阶阶段：日期/缺失证据案例、CFPB 金融投诉（5,219 条，双 teacher 一致才保留）、hard-v1 技能数据、devtools-v1 代码数据；
- 27B 专属私有语料 145,840 records（含 prompt injection、agent 会话、PII、grounding 等），训练前对 102 个评测分区做污染筛查，移除 6,388 条。

## 训练与校准

- 小型号：LoRA rank 16/α32，CE，2 epochs，lr 1e-4（0.8B）/ 5e-5（4B/9B），one-cycle；选项乱序 + "none of the above" + 干扰项增强；
- 27B：8×H200（FSDP2）1 epoch，backbone lr 2e-6、head lr 1e-4，1,140 步，约 129 GPU-hours；v2 = 全量微调与 v1 LoRA 版按 **0.85:0.15 权重平均**；
- 校准：单温度最小化 NLL（held-out 拟合，refit 评估后维持原值）。

## 评测

- transfer-v4 locked test：0.8B 0.697 → 4B 0.838 → 9B 0.852 → **27B 0.889**（Jev 0.857）；
- 9B 校准后 ECE 0.103→0.041，confident errors 8.2%→2.4%；
- Community Decision Index：27B 52.3（Jev 54.0）。

## 自己动手微调

数据格式和 API 请求完全一样，只是每个问题多一个 `label`（Choice 是选项名、Noul 是 true/false、Score 是等级序号），留出 10–20% 做评测：

```bash
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b \
    --epochs 2 --lr 2e-5 --batch 1 --accum 8 --dtype bf16 --checkpointing 1 --device cuda --out runs/mine

uv run python -m kev.benchmark --run runs/mine --data heldout.jsonl --out runs/mine-eval
uv run --extra serve python -m kev.serve --run runs/mine --port 8009
```

`--init_from` 是关键：先加载已发布模型的适配器和决策头，再在它之上学你的领域。Kev 文档记录的教训：同一份数据，从基座直接微调只有 0.33（已发布模型 0.84）；用 `--init_from` 保住 0.83，新领域 0.88。

Kev 文档给的实测：

| 场景 | 微调前 | 微调后 |
| --- | --- | --- |
| 示例客服工作流准确率 | 67.7% | 73.6% |
| 5% 错误预算下可自动化比例 | 34% | 48% |
| 5,219 条金融投诉留出集准确率 | 0.804 | 0.904 |

一次 Kev-4B 训练在 H100 上约 1 美元。提醒：只有 400 条数据时增益落在噪声里——**先掂量数据量**；这些增益是"分布内"的。

## 原文

- [Kev 仓库](https://github.com/jaredpalmer/kev)
- [模型卡](https://github.com/jaredpalmer/kev/tree/main/docs/model-cards)——每个阶段的训练数据与成本
