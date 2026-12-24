---
slug: /open-source/lev
sidebar_position: 3
title: Lev
description: Interfaze AI 的 Lev：200k 真实公开数据集样本，CE + Brier + ordinal 三项损失，按"题型 × 读出模式 × 选项数区间"分桶拟合温度，ECE 0.43 → 0.08
keywords: [Lev, Interfaze, reflex-4b, Brier, ordinal loss, 分桶温度, S1Bench, 防污染]
---

# Lev

> **开发方 · Interfaze AI**：YC 2026 春季批次创业公司（旧金山，创始人/CEO Yoeven D Khemlani，旧名 JigsawStack），主打"确定性任务"的新架构——专用 DNN/CNN 与 transformer 结合的 MoA，覆盖 OCR、音频、结构化抽取；Lev 是其开源决策模型与 levbench 评测的配套项目。

Interfaze AI 的 Jev 式决策模型（发布 preset 称 **reflex-4b**），配套 `levbench`。它的 [TRAINING.md](https://github.com/InterfazeAI/lev/blob/main/docs/TRAINING.md) 是所有开源方案里写得最完整的一份训练 How-to。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.5-4B **instruct**（LoRA r=32，32.8M 可训练参数） |
| 数据 | 20 万条，来自 29 个来源（26 个公开数据集），**非蒸馏** |
| 损失 | CE + 0.50 × Brier + 0.25 × ordinal |
| 校准 | 按"题型 × 读出模式 × 选项数区间"分桶拟合温度 |
| 结果 | reflex-4b S1Bench **0.719**；未调优 27B + label-token readout 0.7582 |
| 榜单 | reflex-4b **=38** · Full 35.47 / Public 39.20（27B-FP8 实验版 =15 · Full 58.77） |

## 训练数据

- 代表来源：ag_news、emotion、dbpedia_14、race/sciq/arc、snli/anli、snips、**banking77（77 选项）**、**clinc_oos（151 选项）**、sst5/yelp（Score 5）、imdb、StrategyQA（Noul）、toxic-chat、BeaverTails；
- banking77 + clinc_oos 占混合权重 **25%**（>26 选项的大词表源，供 Mode B 独立头训练）；
- 每源 paraphrase 指令、Noul 带极性翻转；choice 选项子采样/打乱/去描述；
- **防污染守卫先于数据加载运行**：封禁 S1Bench 全部 13 个评测子集（含未运行的 7 个），违例直接报错；
- 10% 样本做**弃权构造**：把别源 state 与问题配对，监督均匀分布。

## 损失与流程

$$
\mathcal{L} = \text{CE} + 0.50 \times \text{Brier} + 0.25 \times \text{ordinal}
$$

ordinal 项只用于 Score/Noul，按与真值的平方距离加权概率质量。训练文档的原话："交叉熵只优化 argmax，容忍过度自信。"

五步顺序（前两步零训练）：① 未训练基线 label-token readout → ② 拟合温度（ECE **0.43 → ≈0.08**）→ ③ Mode B + router → ④ LoRA 微调（1×H100 约 7.8 小时，18,750 步）→ ⑤ belief reward 的 RL（规划中）。

工程细节：三路切分 train 80% / calibration 10% / test 10%，切分前先 shuffle；Noul 是 9 档 rating token 不是二分类；长度分桶把 padding 从 4.43× 降到 1.43×。

## 校准：分桶温度

每个 `(question_type, readout_mode)` 桶、Choice 再按选项数 band 各拟合一个温度；每桶按逐行/逐任务族两种加权各拟一次，留 held-out family 择优；**样本不足 50 的桶保持 T=1.0**，绝不借用他桶的标量。校准函数遇到名为 test 的切分会直接报错。

## 结果

- 未调优 Qwen3.8-27B + label-token readout：S1Bench **0.7582**（与 Jev 差距主要在校准：0.1214 vs 0.0764）；
- 发布 preset reflex-4b（4b-instruct + 温度）：**0.719**；Base 版微调只有 0.489——**chat prompt 风格值 5.7 分**。

## 部署

```bash
pip install "lev[serve] @ git+https://github.com/Abhinavexists/lev#subdirectory=packages/lev"

lev serve --checkpoint interfaze-ai/lev --host 0.0.0.0 --port 8000
```

## 原文

- [Lev 训练文档](https://github.com/InterfazeAI/lev/blob/main/docs/TRAINING.md)
- 权重：[`interfaze-ai/lev`](https://huggingface.co/interfaze-ai/lev)
