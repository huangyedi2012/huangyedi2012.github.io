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

## 源码拆解：kev.train.py 里发生了什么

本节读自官方仓库 `jaredpalmer/kev`（Apache-2.0）：`train.py` 是训练入口，`model.py` 定义编码与架构，`data.py` 定义数据构建与增强。前面几节讲"是什么"，这里把"怎么实现"摊开。

### 样本输入：带标签的 API 请求

训练样本就是 API 请求体加上标签，一行一个 JSON（`kev.data.load_records`）：

```jsonl
{"state": "我看到两笔 #4411 的扣款……",
 "questions": {
   "team":     {"type": "choice", "instructions": "Which team should handle this ticket?",
                "criteria": {"billing": "Payments and refunds", "shipping": "Delivery problems", "other": null},
                "label": "billing"},
   "angry":    {"type": "noul",  "instructions": "Is the customer angry?", "label": false},
   "priority": {"type": "score", "criteria": ["low", "normal", "high"], "label": 2}}}
```

标签规则：Choice 填选项名、Noul 填 true/false、Score 填等级序号（从 0 起）。`materialize` 之后，内部记录与 `/v1/systemone` 的服务路径字节一致（走同一个 `api.to_record`）——**训练格式与服务格式不可能是两套**。

三个训练来源（`training_requests`）：

1. **冻结套件的训练分区**（`--suite evals/v7/decision-v7`）：套件清单记录基座 pin、可训练源与 eval-only 源；
2. **现场从公开数据集构建**（`--n_per_source`）：seed 决定采样与排列，每条记录带行级 sha256 溯源；
3. **你自己的 JSONL**（`--data`）：可与 `--replay` 混入套件训练分区，delta 微调不忘旧配方。

防污染是硬约束：eval-only 源（MMLU、emotion、tweet_offensive、qnli、paws、sciq）一旦出现在训练集，训练函数**直接抛错**——MMLU 被永久列为知识探针，不靠自觉。

### 数据处理：形状随机化 + 三层增强

公开数据集先被"渲染"成各种 API 形状（`data.py` 的转换器）：

- state 形状：15% `{"document": …}`、10% ticket 对象、7% 消息列表、其余纯文本；
- instructions：15% 附带 focus 提示；选项描述：30% 留 null、10% 结构化对象——模型对 schema 形状鲁棒，而不是只会读一种模板。

Choice 问题的增强（`augment`，每个 epoch 重新抽取）：

| 概率 | 操作 |
| --- | --- |
| 恒定 | **选项顺序随机排列**（键不携带信息） |
| 0.10 | 加入 "None of the above" **作为正确答案**——真实选项被移除 |
| 0.12 | 加入 none 作为**错误干扰项** |
| 0.15 | 加入完全无关的干扰项（坏天气、紫色、煎饼、报税） |

none 措辞有 13 种变体——第一版训练真的学到过"这种措辞 ⇒ 选它"的捷径。更妙的是 `none_pair` 最小对：同一 state 渲染两次，唯一差异是真实选项是否还在列表里（none 一次错、一次对），逼模型只能靠"证据是否匹配某个选项"作答。带软目标的样例（如"不可知"的均匀分布）只做排列增强——插入或移除选项会改变软目标的含义。

### 模型架构：打包、块因果掩码与指针头

编码（`model.encode`）把一条记录压成一个序列：

```text
[<state>] 工单正文……
[<q>] 该交给哪个团队？ [<opt>] 账单 [</opt>] [<opt>] 物流 [</opt>] [<decide>]
[<q>] 客户生气吗？                                     [<decide>]
  seg:  0 0 0 …      1 1 1 1 1 1 1 1 1 1            2 2 … 2
```

五个分隔符复用 Qwen 现成特殊 token（`<|fim_prefix|>`、`<|fim_middle|>`、`<|box_start|>`、`<|box_end|>`、`<|fim_suffix|>`），不新增 embedding；调用方文本先被改写（`<|x|>` → `<¦x¦>`）再分词——**选项边界无法用正文伪造**。

![Kev 的记录打包与块因果掩码：state 段对所有问题分支可见，分支之间互相不可见，分支内部保持因果](/img/kev-packing-mask.svg)

- **块因果掩码**按段计算：

$$
\text{allow}(i,j) \iff j \le i \ \wedge\ \big(\mathrm{seg}_j = 0 \ \lor\ \mathrm{seg}_j = \mathrm{seg}_i\big)
$$

- **位置 id 从 state 末尾继续**：每个问题看到的 state 与单独提问时逐位一致——这是 Archer Hume 架构图里"分支各自带一份 state 副本"的等价实现；
- **无词表头**：`AutoModelForCausalLM(...).model` 只取主干，Kev 从不生成文本。

![Kev 的指针头：读出标记的隐状态作为查询，每个选项结尾的隐状态作为键，双线性点积打分后经温度 softmax 得到概率](/img/kev-pointer-head.svg)

指针头（`PointerHead`）是双线性打分，从零训练：

$$
z_i = \frac{(W_k h_i)^\top\,(W_q h_{\text{decide}})}{\sqrt{d_p}}, \qquad p = \operatorname{softmax}\!\left(\frac{z}{T}\right), \quad d_p = 256
$$

- $h_{\text{decide}}$ 是 `<decide>` 的最终隐状态（查询），$h_i$ 是每个选项 `</opt>` 的最终隐状态（键）；
- 温度 $T$ 训练时恒为 1，发布前在开发集上拟合、随检查点发布（`head.pt`）——只影响推理，不改 argmax；
- 实现细节：混合骨干（Qwen3.5 的 Gated DeltaNet 层）执行不了块因果掩码，改为**逐问题一行**（state + 该问题分支）；`--shared_prefix` 让 state 只跑一次、梯度仍流回 state，与逐行形式精确一致（fp32 下约 1e-5，有测试保证）。

### 损失函数：交叉熵为核，四个可选修正

核心是每个问题选项 logits 上的交叉熵，对一条记录取问题平均（`question_loss`）：

$$
\mathcal{L}_{\text{CE}} = -\log p_\theta(y)
$$

带软目标时（`target` 字段，如"不可知"的均匀分布）换成软目标交叉熵：

$$
\mathcal{L}_{\text{soft}} = -\sum_k t_k \log p_\theta(k)
$$

三个**互斥**的修饰项——源码强制一次只能开一个：

| 开关 | 作用 |
| --- | --- |
| `--label_smoothing ε` | 目标变为 $(1-\varepsilon)\,\mathrm{onehot} + \varepsilon/K$ |
| `--brier_w λ_B` | $\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_B \sum_k (p_k - o_k)^2$（$o$ 为 one-hot） |
| `--focal_gamma γ` | $\mathcal{L} = (1-p_y)^{\gamma}\,\mathcal{L}_{\text{CE}}$ |

Score 题可加 **ranked probability score**（`--ord_w`），对有序等级惩罚概率质量的错位分布：

$$
\mathcal{L}_{\text{ord}} = \lambda_{\text{ord}} \cdot \frac{1}{K-1}\sum_{c=1}^{K-1}\Big(\sum_{k\le c} p_k \;-\; \mathbb{1}[y \le c]\Big)^2
$$

另有两个默认关闭的**辅助损失**（研究开关）：

- **锚定损失** `--anchor_w`：对带 target 的记录，把冻结基座的 zero-shot 分布当老师——$\lambda_a \cdot D_{\mathrm{KL}}(p^{\text{base}} \,\|\, p_\theta)$，选项集合不一致时自动跳过；
- **排列 KL** `--perm_kl`：同一问题在两种选项顺序下各前向一次，$\tfrac{1}{2}\big(D_{\mathrm{KL}}(p_1\|p_2) + D_{\mathrm{KL}}(p_2\|p_1)\big)$，默认作用于 30% 的合格记录——直接对着"选项顺序敏感性"训练。

归一化也有讲究：none-pair 兄弟样本不会膨胀某条记录的权重——损失按积累组里的**源记录数**归一。

### 训练工程：显存账本

变长记录 + 自定义掩码用不了现成 collator，`train.py` 自带一套排程：

- `--length_sort 1`：每步的记录按长度发牌、二分搜索切出均衡 micro-batch——SFT 语料上关键路径从 4.3× 压到 1.4× 真实 token 数；
- `--pass_tokens_max`：按精确 token 形状给每次前向设上限，超了自动加 micro-batch；
- `--row_budget`："长 state × 多问题"的记录可按问题拆成多次前向；
- `--full_ft 1`：全量微调用 bf16 权重 + fp32 master（单卡 master 放主存，多卡 FSDP2）——27B 的 129 GPU-hours 走的就是这条路径；
- 优化器 AdamW（weight decay 0.01、梯度裁剪 1.0）+ OneCycleLR（10% warmup）；指针头可单独设 `--head_lr`（27B 配方：backbone 2e-6 / head 1e-4）；
- 训练上下文默认 state ≤384 / 分支 ≤1024 / 整条 ≤2048 token，超限记录被丢弃并打印数量；服务端上限则是 64k state + 8k 分支；
- 检查点携带 `training_config.json`（全部参数 + 套件 sha256 + 基座 pin）——"可复现"三个字的字面含义。

:::note[与架构推断的对应]
Archer Hume 推断的三个组件在 Kev 里各有对应：**块因果掩码** = "共享 state、隔离分支"；**row form / 共享前缀** = "state 编码一次"；**指针头** = 他比较的两种读出设计中的 pointer-style scorer。Kev 是把那份架构推断变成可运行代码的第一个完整实现。
:::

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
