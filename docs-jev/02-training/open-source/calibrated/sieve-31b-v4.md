---
slug: /open-source/sieve-31b-v4
sidebar_position: 2
title: Sieve-31B-v4
description: "Sthānika AI 的 Sieve-31B-v4：Gemma 4 31B 骨干（10 层 global 双向 + 50 层滑窗因果）、在 Answer: ( 处读选项标签 logits、全参 CE + 0.3×Brier 两阶段训练（双 seed 混合 + rank-32 LoRA 0.75 合并）、全局 + 22 类温度校准，Apache-2.0"
keywords: [Sieve, Sthanika, Gemma 4 31B, 双向注意力, letter readout, Brier, 权重混合, LoRA, 温度缩放, 决策模型]
---

# Sieve-31B-v4

> **开发方 · Sthānika AI**：印度海得拉巴的独立研究实验室（2026 年 6 月成立），是二十年历史的数字创新公司 PurpleTalk 的研究部门，由联合创始人 Sridhar Muppidi 领导。"Sthānika" 梵语意为"本地的"——信条是小而专、可自托管的开源模型；Sieve 已在 PurpleTalk 的产品 Ello 与 Mina 中落地。

Sthānika AI 的 31B 决策模型（sieve.one），基座 gemma-4-31B-it。训练细节公开得非常完整（损失系数、混合权重、GPU 时数俱全）。权重 **Apache-2.0**。

| 项目 | 内容 |
| --- | --- |
| 基座 | google/gemma-4-31B-it（revision `842da37`） |
| 结构 | 60 层 decoder（10 层 global 双向 + 50 层 sliding-window 因果）；在 `Answer: (` 处读输出层选项标签 logits（≤255 路），不生成文本 |
| 数据 | Stage 1：1,012,882 条记录（1,307,608 题）；Stage 2：96,000 条混合集（14.5% 新数据 + replay，实跑 38,400 条） |
| 损失 | 选项标签 logits 上的 CE + 0.3 × multi-class Brier |
| 训练 | Stage 1 全参 29.29B、双 seed 7,914 步 + 0.35/0.35/0.30 混合；Stage 2 rank-32 LoRA 300 步，按 0.75 强度合并 |
| 校准 | 全局 T=1.167 + 22 个 per-category 温度（按"题型 × 选项数 × state 种类"） |
| 结果 | DI 0.3 public suite **72.01**；校准 split ECE **0.008** |
| 榜单 | Decision Index 0.4.1 **=3** · Full 71.52 / Public 72.01 |

下文先拆模型结构（骨干配置、注意力规则、读出与两序平均），再展开两阶段训练（Stage 1、权重混合、Stage 2、发布合并），最后看校准与评测。

## 模型结构

### 一次前向，直接读出选项概率

Sieve-31B-v4 沿用 Gemma 4 31B 的 60 层 decoder，**不新增头、不生成文本**；改的只有两件事：怎么排 prompt、从哪读概率。一条请求（state + 若干带类型的问题）按 Gemma 自己的 chat template（thinking off）编码：system turn → 一个 user turn（问题清单 + state）→ 每个问题一个块（指令 + 带标签选项），每个问题块以 `Answer: (` 结尾。

每个 `Answer: (` 位置取末位隐状态，经**模型自己的输出层**（与 token embedding 绑定的 262,144 词表矩阵）得到 logits，只取该问题选项标签（A、B、…，2–255 个）对应的位置，经基座保留的 final logit softcap 30 和分类温度 $T_c$ 后做 softmax：

$$
\tilde z_k = 30 \tanh\!\left(\frac{z_{\ell_k}}{30}\right), \qquad
p(k) = \frac{\exp(\tilde z_k / T_c)}{\sum_{k'=1}^{K} \exp(\tilde z_{k'} / T_c)}
$$

- $z_{\ell_k}$ 是选项标签 token $\ell_k$ 的原始输出 logit，$K$ 是本题选项数（2–255），$T_c$ 是分类温度（见「校准」）；
- 训练时温度为 1，softcap 保留在输出端；最终概率只在本题的 $K$ 个标签上归一，不经过整词表；
- 若要更多选项（>255），模型直接拒绝；`score` 题的等级也走同一套读出。

![Sieve-31B-v4 架构：prompt 由 shared block 与问题块组成，60 层 decoder 中 10 层 global 双向、50 层滑窗因果，在各问题 Answer: ( 位置用模型自己的输出层读选项标签 logits，经 softcap 与分类温度 softmax 得到选项概率](/img/sieve-architecture.svg)

### 骨干配置

配置来自模型仓库的 `config.json`：

| 项目 | 配置 |
| --- | --- |
| 层数与类型 | 60 层 decoder：50 层 sliding-window + 10 层 global（第 5、11、…、59 层，每 6 层 1 个） |
| 隐藏维度 | hidden 5,376；MLP 21,504（GELU tanh）；RMSNorm ε=1e-6 |
| 注意力头 | 32 个 Q head；sliding 层 head_dim 256 / 16 个 KV head；global 层 head_dim 512 / 4 个 KV head |
| RoPE | sliding 层 θ=10⁴；global 层 θ=10⁶、partial rotary 0.25（proportional） |
| 窗口与上限 | 滑窗 1,024 token；位置上限 262,144；训练 prompt 上限 16,384 token |
| 输出端 | 词表 262,144，embedding 与输出层 tied；final logit softcap 30；embedding 与所有 norm 保持基座权重 |
| global 层的 K/V | `attention_k_eq_v = true`：V 复用 K 的投影，没有独立 `v_proj` |
| 权重与显存 | bf16、13 个 safetensors shard，权重 58.3 GiB；同架构 v3 的 serving 峰值 81.4 GiB |
| 读出元数据 | `head.pt`：选项标签与 prompt 格式、注意力规则、服务策略、全局与分类温度 |

两点部署注记：

- global 层没有独立 `v_proj` 是 Gemma 4 的共性坑——给 `k_proj` 挂 LoRA 时推理端要同步到 `v_proj`（见 [Gemma 4 31B 架构](/models/gemma-4-31b)）；Sieve-31B-v4 发布的是已合并的 dense 权重，不需要挂 adapter；
- 单张 96 GB GPU 能跑完整个公开 Decision Index 请求集，较短的请求可放进 80 GB 卡；`sieve` 0.5.2 起可用 `devices="cuda:0,cuda:1"` 按层把 decoder 切到多卡（官方评测用 2 张或 4 张 A100-40GB）。

### 注意力：10 个 global 层双向，50 个滑窗层因果

Gemma 4 原本 60 层全部因果。Sieve 只把 **10 个 global 层的因果掩码去掉**，改为块双向；50 个 sliding-window 层原样保留因果 + 1,024 窗口。训练与推理使用同一套规则，`head.pt` 记录规则，`sieve` 加载模型时设置。

- **单问题**：整条 prompt 是一个块，global 层里每个 token 都能读到所有 token（前与后）——state 在问题与选项的上下文中被双向重读；
- **多问题**：system turn + 问题清单 + state 构成 shared block（段 0），每个问题是一个块（段 $k$）。在 global 层：shared 只读 shared（双向）；每个问题块读 shared + 自己（双向）；问题之间互不可见——问题 1 看不到问题 2 的选项，反之亦然；
- **滑窗层**：所有位置保持基座的因果滑窗，不按问题块隔离；位置 $i$ 只读 $[i-1023, i]$。

两类层的允许注意条件（行 $i$ 是发起注意的位置，列 $j$ 是被注意的位置）：

$$
\text{allow}_{\text{global}}(i,j) \iff \mathrm{seg}_j = 0 \ \lor\ \mathrm{seg}_i = \mathrm{seg}_j
$$

$$
\text{allow}_{\text{sw}}(i,j) \iff j \le i \ \land\ i - j < 1024
$$

其中 $\mathrm{seg}_0$ 是 shared block，$\mathrm{seg}_k$ 是问题 $k$ 块。global 规则里**没有 $j \le i$ 因果项**，这就是"双向化"；它也不需要像 [Kev 的块因果掩码](../supervised/kev.md) 那样在因果项上按 seg 隔离——global 层直接整块互读、跨块屏蔽，滑窗层保留原样因果。

![Sieve-31B-v4 注意力规则：10 个 global 层在块内双向——shared block 只读自己，每个问题块读 shared 与自身，问题之间屏蔽；50 个 sliding-window 层保持因果，窗口 1,024 token](/img/sieve-attention-rule.svg)

**Shared state 的 K/V 复用**：多问题请求且 shared block ≥ 2,048 token 时，`sieve` 把 shared block 的键/值只算一次，复用于每个问题和两种选项顺序，结果与逐题计算相同。这是纯 serving 优化（与 Kev 的共享前缀思路一致），不改变模型输出。

### 两序读出（choice 题）

- 对选项可重排的 `choice` 题读两次：按选项原序一次，再把选项循环移位一半读一次，把两组的**对数概率向量逐项平均**；这样可抵消模型对标签字母位置的偏好；
- 标记 `"permute": false` 的问题保持原序只读一次；
- `noul` 是 yes / no 两选项题；`score` 是 2–10 个有序等级，走同一套读出（把等级当选项），但训练数据里没有 `score`，模型卡将其列为限制；
- 温度 $T_c$ 只用于校准，不改变任何答案的 argmax；`load_sieve(..., temperature=1.0)` 返回未校准的原始概率。

## 两阶段训练

发布权重不是一次训练的直接产物，而是四步：**Stage 1 两个 seed 全参微调 → 与基座按 0.35 / 0.35 / 0.30 混合 → Stage 2 rank-32 LoRA 定向改进 → 按 0.75 强度把 delta 合并回 dense 权重**，最后才拟合温度。训练文件不公开，但仓库附了 `training_config.json`（完整超参、样本数、增强概率与文件 SHA-256）、`training_metrics.json` 与 `train.log`。

两阶段共用同一个基础损失：每个问题在自己的 $K_q$ 个选项标签上算交叉熵，再加 0.3 权重的多分类 Brier 项（下面是单题形式；模型卡未写明 Brier 是否按 $K_q$ 归一，0.3 是公开系数）。Brier 作为严格适当评分规则的作用见 [Brier 分数](/llm-training/loss-functions/brier-score)：

$$
\mathcal{L}^{(q)}
= -\log p_\theta(y_q)
+ 0.3 \sum_{k=1}^{K_q}\big(p_\theta(k) - \mathbb{1}[k = y_q]\big)^2
$$

![Sieve-31B-v4 两阶段训练：Stage 1 两个 seed 各做全量微调，从 21 个候选里选出 0.35/0.35/0.30 混合；Stage 2 训 rank-32 LoRA 并以 0.75 强度合并，最后拟合温度](/img/sieve-two-stage-training.svg)

### Stage 1：全量微调（seed 0 与 seed 1）

**训练范围**：60 层 decoder 的全部 linear projections（注意力 q/k/v/o + MLP），共 **29,286,727,680 参数（29.29B）**；token embedding（与输出层 tied）与所有 norm 冻结，保持基座值。10 个 global 层在训练时即为双向，滑窗层因果。

**数据**：

- 训练集 **1,012,882 条记录 / 1,307,608 个问题**，两个 seed 读同一个文件；文件携带 205,487 题的缓存基座预测，但在 Stage 1 权重设为 0（只用金标）；
- Stage 1 校准 split：10,720 条记录 / 16,120 题；held-out `ckpt_dev`：11,041 条 / 16,509 题；训练监控取其中一个 6,000 题样本（每个 run 单独抽，不用于选权重）；
- 一条记录的所有问题按注意力规则共用一次 state 前向，以 ≤16,384 token 为包打包；**超长记录丢弃、绝不截断**（实际 0 条被丢）。

**数据增强**（`training_config.json` 给出的概率）：

| 增强 | 概率 / 规则 |
| --- | --- |
| Choice 选项置换 | 恒定（每题重排） |
| "None of the above" 作为正确答案 | 0.03 |
| "None of the above" 作为错误选项 | 0.12 |
| 无关干扰项 | 0.15 |
| "None of the above" 最小对 | 0.10 |

增强只改选项的呈现方式（置换、插入/移除 none 与干扰项），目的都是逼模型按证据匹配选项，而不是靠位置或措辞捷径。公开数据集**绝不使用其 test/validation split**，训练文件 SHA-256 记录在 `training_config.json` 与 `provenance.json`。

**优化与工程**：

| 项目 | 配置 |
| --- | --- |
| 损失 | CE（选项标签 logits）+ 0.3 × multi-class Brier |
| 优化器 | AdamW，betas (0.9, 0.95)，weight decay 0.01，梯度裁剪 1.0 |
| 学习率 | 2e-6；5% 线性 warm-up，再余弦衰减到 0.1× |
| 训练量 | 1 epoch，128 记录/步，7,914 步 |
| 打包 | 单条记录多问题共享一次 state 前向，≤16,384 token/包 |
| 数值 | bf16 权重 + Kahan 补偿更新；AdamW 一二阶矩 fp32 放 CPU 内存；梯度检查点 |
| 硬件与耗时 | 每个 seed 8×NVIDIA A100-SXM4-40GB，约 108 小时（108.1 / 108.7 h）；两个 run 合计约 1,735 GPU-hours |

**两个 seed 与 held-out 监控**（6,000 题样本，step 7,914）：

| run | accuracy | NLL |
| --- | --- | --- |
| seed 0 | 0.9203 | 0.2045 |
| seed 1 | 0.9158 | 0.2097 |

模型卡明确：这组监控数字不参与权重选择——权重选择在内部测试集上做。

### Stage 1 → 混合权重：21 个候选选 1

候选空间共 21 个：

- 两个 run 在 **50% 与 100% 步数**（4 个检查点）× 与基座按 **0.5 / 0.7 / 0.85 / 1.0** 混合 = 16 个；
- 两个终版 run 的平均 × 与基座同 4 档混合 = 4 个；
- 1 个逐层混合（per-layer blend）= 1 个。

21 个候选全部在**内部测试集**上比较；模型卡强调 Decision Index 基准未参与选权重（Stage 2 的技能选择参考了公开 0.3 套件，见下文）。最终选中：

$$
W_{\text{stage1}} = 0.35\,W_{\text{seed0}} + 0.35\,W_{\text{seed1}} + 0.30\,W_{\text{backbone}}
$$

两个 seed 都取 step 7,914，与基座在 fp32 下加权平均——相当于在权重空间把两个微调解往基座拉回 30%。权重平均会收缩 logits、导致欠自信，因此校准必须在最终发布权重之后重新拟合（见「校准」）。

### Stage 2：rank-32 LoRA 定向改进

**适配器与起点**：

- 起点是 $W_{\text{stage1}}$；
- 在 decoder projections 上训练 **rank-32 LoRA**（alpha 32，fp32 adapter，dropout 0），损失与注意力规则同 Stage 1；训练完把 LoRA 合并进 dense 权重。

**数据混合**：96,000 条混合集按 750 步排程布置；实际只跑 **300 步 × 128 条 = 38,400 条**。其中新数据 **5,580 条（14.5%）**：

| 新数据技能 | 条数 |
| --- | --- |
| 基于链接的钓鱼邮件判定 | 1,600 |
| stance（VAST 训练 split） | 1,800 |
| BANKING77 intents | 900 |
| 群组排序（Habermas Machine 训练队列，与其评测队列无重叠） | 780 |
| 和弦质量 | 500 |
| **合计** | **5,580（14.5%）** |

- 其余约 32,820 条 replay Stage 1 训练数据，避免定向新数据冲掉原有能力；
- 其中 1,600 条 replay 记录另带一项 **0.2 权重**的蒸馏项，对齐基座模型与 Stage 1 权重的缓存预测（cached predictions）；
- **技能选择**：从对 Stage 1 权重逐 benchmark 的复查中选出（复查包含公开 Decision Index 0.3 套件），但**没有用任何 Decision Index 测试题训练**。

**优化与耗时**：

| 项目 | 配置 |
| --- | --- |
| 优化器 | AdamW，betas (0.9, 0.95)，weight decay 0.01，梯度裁剪 1.0 |
| 学习率 | 3e-5；4% 线性 warm-up，按 750 步排程余弦衰减到 0.1×；实际跑到第 300 步 |
| 步数与批量 | 300 步 × 128 条/步 = 38,400 条 |
| 硬件 | 6×NVIDIA A100-SXM4-40GB，6 小时 10 分（37 GPU-hours） |
| 数据划分 | 校准 split 10,634 条 / 15,972 题（供发布温度拟合）；held-out 10,971 条 / 16,379 题 |

### 发布权重：0.75 强度的 delta 合并

Stage 2 的产出是 LoRA 带来的 delta（即 $W_{\text{stage2}} - W_{\text{stage1}}$）。发布时不直接用 full strength，而是：

$$
W_{\text{release}} = W_{\text{stage1}} + 0.75\,\big(W_{\text{stage2}} - W_{\text{stage1}}\big)
$$

- **步数 300 与强度 0.75 都在 Stage 2 训练前固定**，不是看榜调出来的；
- 合并在 fp32 下计算，最后只向 bf16 舍入一次；
- 发布的是单个 dense checkpoint，没有 adapter：`model-*.safetensors`（13 shard）就是合并后的权重，`head.pt` 提供读出标签、注意力规则、服务策略与温度；
- 合并之后才在 Stage 2 校准 split 上拟合温度。

## 校准

温度表在**最终合并权重**上拟合，使用未参与训练与选权的 Stage 2 校准 split（15,972 题）；serving 按两序读法（`orders: 2`）读取，拟合目标是最小化 NLL：

- **全局温度** $T = 1.167$；
- **22 个分类温度**（0.850–1.333）：类别 = 题型 × 选项数桶 × state 种类；
  - 题型：`choice` / `noul`；
  - 选项数桶：2 / 3-4 / 5-9 / 10-25 / 26+；
  - state 种类：空（empty）/ 文本（text）/ 结构化 JSON（struct）；
  - 查表从最具体类别往粗里回退（如 `choice:3-4:text` → `choice:3-4` → `choice`），都没命中则用全局 T=1.167；每类至少 200 题。

| 校准 split（15,972 题） | NLL | ECE |
| --- | --- | --- |
| 每类温度（发布） | 0.1741 | 0.0082 |
| 单一全局 T=1.167 | 0.1736 | 0.0080 |

在这份校准 split 上，单一全局温度的 NLL / ECE 反而略好，但最终发布的仍是 22 类温度表（模型卡同时公布两行）。温度不改变任何答案的 argmax，只影响概率校准；`load_sieve(..., temperature=1.0)` 返回未校准概率。背景见 [温度缩放与 ECE](/llm-training/loss-functions/calibration)。

## 结果

- DI 0.3 public suite **72.01**（raw index 78.72，breadth 71.55；v3 为 71.68）：43 个 benchmark、140,178 个可评分请求全部作答（覆盖率 100%）——无截断、无报错、无不支持的请求；index 取其中 37 个 benchmark 平均；
- 分项（chance-corrected）：Tools & Automation 87.2 / Retrieval & Classification 75.9 / Language 71.8 / Knowledge & Reasoning 62.6 / Arts & Human Taste 61.6；
- 评测执行：A100-SXM4-40GB 上 56 个 shard，按层切到两个 GPU（内存不够的请求改四卡重跑）；结果数据集随模型卡公开；
- 榜单：Decision Index 0.4.1 **=3** · Full 71.52 / Public 72.01。模型卡说明 0.3 套件的 72.01 是其自跑结果（尚未上公共榜），Full 分包含维护者私测。

## 边界与限制

- **`score` 题型**：训练数据只有 `choice` 与 `noul`；`score` 用同一套读出把等级当选项，但未经过训练；
- **>255 个选项**的 `choice` 会被拒绝（读出只有 255 个选项标签）；
- **不设 token 上限、从不截断**：训练 prompt 上限 16,384 token；超出显存的请求直接报错，而不是截断或给出错误答案；
- 训练数据文件未随模型发布，只给 SHA-256 清单；`training_config.json` / `provenance.json` 记录配方、硬件与文件哈希。

## 原文

- [Sieve-31B-v4 模型卡](https://huggingface.co/sthanika-ai/Sieve-31B-v4)
- [Sieve 代码与 serving（GitHub）](https://github.com/sthanika-ai/Sieve)
- [Sieve-31B-v4 Decision Index 结果数据集](https://huggingface.co/datasets/sthanika-ai/Sieve-31B-v4-decision-index-results)
- 模型仓库内的 `config.json`、`training_config.json`、`head.pt`
