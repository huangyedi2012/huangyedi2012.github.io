---
slug: /open-source/startlux-decision
sidebar_position: 5
title: StartLux-Decision v1.1：RLCD² 与 AutoThink
description: StartLux Labs 的 StartLux-Decision v1.1（arXiv 2610.17309）：字母 read-out + 三阶段训练（软字母 CE SFT → adapter → RLCD² 强化学习），Instant 双向单遍与 AutoThink 门控思考两个变体，0.8B–27B；权重 CC BY-NC 4.0，代码 Apache-2.0
keywords: [StartLux-Decision, RLCD, GRPO, proper scoring rule, AutoThink, Instant, letter readout, 双向注意力, 门控思考, DecisionPivot, Jev Decision Index]
---

# StartLux-Decision v1.1：RLCD² 与 AutoThink

> **开发方 · StartLux Labs**：决策模型公司（论文与港大 Jia Pan / Ngai Wong、深大 Guanhua Chen 等合作），代码 Apache-2.0（[GitHub 1.8k stars](https://github.com/StartLuxLabs/StartLux-Decision)）、[论文 arXiv:2610.17309](https://arxiv.org/abs/2610.17309) 38 页全公开；**权重 CC BY-NC 4.0（非商用）**。

**StartLux-Decision v1.1**（2026-10-14）是 RL 路线里少见的"论文 + 权重 + 服务器"三件套：字母 read-out（直接用原 LM head 读 26 个字母 logit，无额外头），两个变体——**Instant**（单遍前向、full-attention 层双向）与 **AutoThink**（低于门控才写一段思考再重读混合）。它是把"恰当评分规则当 RL 奖励"做成完整可复现流程的代表。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.8 系列（config 为 `qwen3_5` 架构族）；Instant 0.8B / 2B / 4B / 9B / 27B，AutoThink 4B / 9B / 27B |
| 读出 | 最后 prompt token 经原 LM head 读 26 个字母 logit ÷ 按题型温度；>26 选项分组赛（每组 25，前三进决赛） |
| 训练 | 三阶段：全参 SFT（字母软 CE）→ adapter（Lux-Rounds）→ AutoThink：think SFT + **RLCD²** 全参强化；Instant 改双向注意力训练 |
| 奖励 | $r = S(p_1,t) - S(p_0,t) - \lambda\max(0,\lvert\tau\rvert-B)$；S 为 decision-weighted proper scoring rule；GRPO 式、无 value 网络、advantage clip ±5 |
| 数据 | Lux-Release 约 270 万条（27B 80 万）；Lux-Rounds 约 170 万（API 题需双 verifier 一致）；Lux-Think 4k–21k 条/模型 |
| 榜单 | 0.4.1（2026-12-21）：27B Instant **67.92（=7）** / Public 72.88；发布时官方自报 0.3.2 榜 Full 69.12 **第 1**（174 条） |
| 许可 | 权重 CC BY-NC 4.0；推理代码 / 引擎 Apache-2.0 |

## 1. 模型结构

![StartLux-Decision v1.1 架构：state 与字母选项 A–Z 拼成 prompt，进入 Qwen3.5 hybrid 骨干（Instant 的 full-attention 层训练时就改为 prompt 内双向，AutoThink 全程因果），最后 prompt token 用原 LM head 读 26 个字母 logit、除以按题型温度后题内 softmax 得 p0；AutoThink 在 top 概率低于门控时写不超过 4096 token 的思考并重读得 p1，答案取 0.25·p0 + 0.75·p1；RLCD² 用冻结的起始模型副本当打分器，奖励为 proper scoring rule 前后差减思考长度软预算，GRPO 式组相对梯度、advantage 截断 ±5](/img/startlux-architecture.svg)

*图：依据论文 §2–3 与 27B AutoThink 的 `decision_config.json` 绘制。*

### 字母 read-out：连读出头都省了

选项标 A–Z，在**最后一个 prompt token** 上直接用基座的 LM output projection 读 26 个字母 logit（id 32–57），除以该题型温度后在候选内 softmax——没有任何新增参数（`decision_config.json` 的格式名就叫 `lodestar-letter-readout-v1`）。这与 THX-02 / d3 的"独立 readout 矩阵"、Kev 的 pointer head 都不同：模型输出空间本身就是答案码。超过 26 个选项走 `wide_choice` 分组赛：每组 25 个并行读，各组前三进入决赛轮。

### Instant vs AutoThink：双向是训练出来的，不是推理开关

- **Instant**：单遍前向零生成；full-attention 层在 **Stage 2 就改用双向掩码训练**（论文给了 4B/9B 是 32 层中的 8 层；线性注意力层保持因果）。vLLM 插件的掩码规则：query 可读 key 当且仅当 $k \le q$ 或（$q$ 与 $k$ 都在 prompt 内）。
- **AutoThink**：全程因果（为自回归思考保留生成能力）。先单遍读出 $p_0$，**top 概率低于门控才思考**：写 ≤4,096 token 的短思考（temperature 0.6 / top-p 0.95），再重读字母得 $p_1$，最终答案 $0.25\,p_0 + 0.75\,p_1$——融合权重是拿 held-out **Brier** 选出来的。服务端默认 gate 0.6，论文/榜单数字用 0.9（请求可覆盖 `gate` / `think_mode` / `think_budget` / `mix`）。
- **定位分工**：Instant 高并发低延迟（H200 中位 25–52 ms）；AutoThink 在需要多步核查的 DecisionPivot 上比 Instant 高 11.5–18.4 个百分点（27B 86.9 vs 75.4），代价是不确定题要付思考时间。`think_mode=never` 即同 checkpoint 关思考。

## 2. 损失函数

### Stage 1/2：字母位置上的软交叉熵

SFT 目标是**最后 prompt 位置上选项字母的软交叉熵**（target 是概率分布而非硬标签）：

$$
\mathcal{L}_{\text{SFT}} = -\sum_{c\in\text{A--Z}} t_c \log p_c
$$

### Stage 3（仅 AutoThink）：RLCD² 强化学习

先监督学习思考（Lux-Think 4k–21k 条），再上 RL。**GRPO 式**组相对策略梯度（无 value 网络，跟随 Dr.GRPO 风格不做组内 std 归一化），clipped surrogate + β·KL（k3 估计器），advantage 截断到 $[-5, +5]$；只挑初始 top 概率 < 0.9 的题进场。奖励是**决策前后打分差**：

$$
r = S(p_1, t) - S(p_0, t) - \lambda \cdot \max(0, \lvert\tau\rvert - B),
\qquad \lambda = 10^{-4},\ B = 3{,}072
$$

其中 $p_0, p_1$ 由**起始模型的冻结副本**读出（frozen scorer，策略模型全参可训）；$S$ 是 decision-weighted proper scoring rule——Brier / log score / 加权三种里发布版选了第三种：权重 $w(c)$ 为均匀密度与 Beta(8,2) 的等权混合（偏向高置信区），有序量表作用在累积概率上。消融显示：长度惩罚主要改善"知道何时停止"（终止率 9B 45.9%→93.9%，平均思考长度 −65%），proper-score 奖励主要改善校准（DecisionPivot pair accuracy 9B 53.3%→59.9%），held-out 精度基本不变。

### 数据与校准

Lux-Release（SFT）约 270 万条 / 27B 80 万条：公开 train split 43.6%、社区 typed-decision 语料 24.4%、15 个 DI benchmark 的 train/dev split 10% 等；Lux-Rounds（adapter）约 170 万条，API 生成题**需两个独立 verifier 一致才保留**；去污染排除 DI 测试集与 JevBench 同组记录，并 hash 确定性排列选项位置抗位置偏置。校准：每阶段后按题型在 held-out 上拟合温度（S1 后发现全部 >1，系统性过自信）；Instant 权重平均（0.8B 3 seeds、其余 4 seeds）后重拟合；另提出 policy-aware calibration（isotonic 映射，修"路由/选择"造成的失准）。

## 3. 工程优化

- **服务**：官方 `startlux-decide` 包（vLLM / llama.cpp / MLX / transformers），原生 `/v1/systemone` schema，`none_probability`（≥0.2 建议视为"无合适选项"，召回 66.3%、误报 2.2%）与 `allow_none` 默认可用；自研 CUDA 引擎 [StartLux-Prism](https://github.com/StartLuxLabs/StartLux-Prism) 直接吃 GGUF。免费 API portal 与 HF Space 在线 demo 均开放。
- **格式**：BF16 + GGUF（Q8_0 推荐，Q4_K_M 最多掉 4.3 分）+ MLX 8/4-bit + FP8 全尺寸齐备；27B AT 量化实测 DI 73.52（BF16）→ 73.20（FP8）。
- **微调插件**：ms-swift 已接入（`--model_type startlux`，`distill_rps`；只覆盖单遍 read-out，AutoThink 门控循环不在框架内；Instant 目录在 v4 会被拒，v5 另有 `startlux_instant`）——见[统一微调工具](../overview.md#统一微调工具ms-swift-的-decision-任务)。

## 评测（论文自报 + 榜单）

论文 Table 4（DI 0.3 公开子集，官方声明**兼作开发集**，不是独立测试；DecisionPivot 才是独立评测）：

| 模型 | DI 0.3 public | DecisionPivot pair acc |
| --- | ---: | ---: |
| 27B AutoThink | **73.37** | **86.9** |
| 27B Instant | 72.83 | 75.4 |
| 9B AutoThink / Instant | 70.45 / 69.96 | 59.9 / 47.5 |
| 4B AutoThink / Instant | 68.21 / 67.88 | 59.9 / 41.5 |
| 2B / 0.8B Instant | 59.14 / 53.75 | 21.1 / 8.1 |

- **榜单**：官方 release notes 自报 27B Instant 在 DI 0.3.2（174 条）**Full 69.12 排名第 1**（Public 72.88）；本站下载的 0.4.1 快照（2026-12-21）上为 **67.92（=7）** / Public 72.88，9B 58.07（=16）、4B 54.80（=19）。
- **校准误差**（DecisionPivot，pp）：AutoThink 2.4/3.3/5.2（4B/9B/27B），Instant 7.3/6.4/5.1，Jev hosted 13.8。

## 部署

```bash
# 官方服务器（原生 /v1/systemone；gate / think_mode / think_budget / mix 可调）
pip install startlux-decide && startlux-decide serve startlux-models/StartLux-Decision-v1.1-27B-AutoThink
```

- 权重：[startlux-models](https://huggingface.co/startlux-models)（Instant 0.8B–27B、AutoThink 4B/9B/27B，CC BY-NC 4.0，商用需联系 StartLux 授权）；在线 demo：[HF Space](https://huggingface.co/spaces/startlux-models/startlux-decision-27b-autothink)。
- 微调：ms-swift `--model_type startlux`。

## 小结

StartLux-Decision v1.1 是把"用恰当评分规则做 RL 奖励"讲得最完整的开源方案：字母 read-out 零新增参数，Instant 用训练期双向掩码换单遍低延迟，AutoThink 用门控把思考只花在不确定的题上、再用按 Brier 选出的 75/25 混合把两次读出拧在一起。RLCD² 的设计有两点特别值得抄：奖励取"思考前后打分差"并由冻结副本打分（稳定且不必训 critic），长度惩罚与评分规则各管一个目标（终止与校准）。短板是权重 CC BY-NC 4.0 不能商用，论文自报的 DI 公开子集兼作开发集、只能看 DecisionPivot；榜单最新快照 27B Instant 67.92（=7）仍居第一梯队。

## 原文

- 论文：[arXiv:2610.17309](https://arxiv.org/abs/2610.17309)（HTML 全文含损失与数据配比）
- 代码与文档：[StartLuxLabs/StartLux-Decision](https://github.com/StartLuxLabs/StartLux-Decision) · [API 文档](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/docs/api.md) · [none_probability](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/docs/none_probability.md) · [vLLM 双向插件](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/docs/vllm_bidirectional.md) · [StartLux-Prism](https://github.com/StartLuxLabs/StartLux-Prism)
- 权重：[startlux-models](https://huggingface.co/startlux-models) · 官网：[decision.startlux.com](https://decision.startlux.com/)
- 微调插件：ms-swift [`--model_type startlux`](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md)（`distill_rps`）
