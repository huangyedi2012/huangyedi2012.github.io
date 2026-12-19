---
sidebar_position: 3
title: 开源复现实践
description: 自己训练一个 Jev 式模型：Kev、Clef、JEV-9B、Lev、Laya、Nimble 的公开配方对照，动手微调 Kev，决策数据的构造方法，以及 Brier、ECE 等评测指标怎么做
keywords: [Jev 开源复现, Kev 微调, 决策模型训练, Brier score, ECE, 温度缩放, RLCD 实现]
---

# 开源复现实践

Jev 的训练细节没有公开，但开源社区在三个月里给出了好几套**完整可复现**的配方。把它们并排看，会发现一条共同的主干，差异只在几个关键选择上。

这篇先讲共同配方，再把各家的选择摆在一起，然后给出三条可以动手的路线。

## 共同配方：五步

```text
① 选骨干      一个现成的预训练模型（Qwen3.5 系列，或 BERT 系编码器）
② 加决策头    冻结骨干，只训练一个小的适配器和一个读出头
③ 造数据      state + 问题 + 已知结果（硬标签，或一组概率）
④ 训练        让预测分布逼近真实结果，并惩罚"过度自信"
⑤ 校准与评测  拟合温度；准确率、Brier、ECE 一起看
```

对照[训练原理](./training-pipeline.md)里的 Jev 五步：第 ① 步对应"后训练"，第 ② 步对应"改造输出路径"，第 ③④ 步对应"合成数据 + RLCD"。

## 六套公开配方对照

先看"模型怎么搭、损失怎么定"：

<div className="table-scroll">

| 模型 | 骨干 | 决策头与适配器 | 损失 | 校准 |
| --- | --- | --- | --- | --- |
| [Kev](https://github.com/jaredpalmer/kev) | Qwen3.5（0.8B / 4B / 9B），冻结；27B 版为 Qwen3.8-27B 全量微调 | LoRA r=16 + pointer head | 正确答案上的交叉熵 | 每个检查点拟合一个温度 |
| [Clef / Clef-flash](https://blog.cloudflare.com/clef-decision-models) | Qwen3.8-27B / Qwen3.5-9B，冻结 | routing head + LoRA r=256 | 标签平滑交叉熵 + Brier；RLCD 作次级目标 | 未公开细节 |
| [JEV-9B](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B) | Qwen3.5-9B，冻结 | LoRA r=16 + 24 槽决策头，共 40.2M（占 0.5%） | KL（老师的分布与模型之间）+ 0.5 × RPS | 温度 |
| [Lev](https://github.com/InterfazeAI/lev/blob/main/docs/TRAINING.md) | Qwen3.5-4B | LoRA r=32，32.8M 可训练参数 | CE + 0.5 × Brier + 0.25 × ordinal | 按"题型 × 读出模式 × 选项数区间"分桶拟合温度 |
| [Laya](https://github.com/NandhaKishorM/laya) | ModernBERT-large（395M，整体微调） | 两层 Transformer 决策头 | RLCD：对加噪的 logits 做 REINFORCE，奖励是恰当评分规则 | 温度 |
| [Nimble](https://github.com/bespokelabsai/nimble) | Qwen3.5-9B | LoRA r=16 | 候选 logits 上的交叉熵 | 温度 |

</div>

再看"用什么数据、花多少算力"：

<div className="table-scroll">

| 模型 | 训练数据 | 算力 |
| --- | --- | --- |
| Kev | `decision-v7`：1 万条公开数据样例、896 条生成的策略样例、来自 60 种生成规则结构的 1,680 条样例 | 4B 的第一阶段：单张 H100 约 1 小时；27B：8 张 H200 全量微调一轮 |
| Clef | 内部合成数据，对字段顺序、提示词、schema 结构做排列组合 | 未公开 |
| JEV-9B | 约 74 万行，其中约 49.8 万行是 Jev 1.13 的输出分布；30% 的样例做选项顺序增强 | 单张 B200 约 3 小时 |
| Lev | 20 万条，来自 29 个来源（基于 26 个公开数据集） | 单张 H100 约 7.8 小时 |
| Laya | `LocalLLaMA/typed-decisions` 的 1,200 个训练样本（6,000 个决策） | Kaggle 的 2 张 T4，约 4–6 分钟 |
| Nimble | 2,676 条"找不同"对比对，另留 324 条做评测 | 文档未给出 |

</div>

从两张表里能读出四件事：

1. **没有谁只用了交叉熵。** Lev 的训练文档说得很直接："交叉熵只优化 argmax，容忍过度自信。" 所以各家要么加上 Brier、ordinal、RPS 这样的校准项，要么用策略梯度直接优化一个恰当评分规则。
2. **温度校准是标配，而且要用独立的校准集。** Lev 的记录是：拟合一个标量，ECE 从 0.43 降到约 0.08。
3. **可训练的参数非常少。** JEV-9B 只动了 0.5%，Lev 是 32.8M。知识的主体留在冻结的骨干里，训练的只是"怎么把表示读成概率"。
4. **数据量从两千多条到七十几万条不等**，取决于目标：只是学会"按 schema 回答"几千条就够，要追平 Jev 的广度就得多得多。

## 路线 A：微调一个现成的开源模型

这是最实用的一条路，适合"我有一批自己的业务数据"。以 Kev 为例。

### 数据格式

和 API 请求完全一样，只是每个问题多一个 `label`。一行一个 JSON 对象：

```jsonl
{"state": {"subject": "Charged twice", "body": "I see two charges for order #4411. Please refund one."},
 "questions": {
   "team":     {"type": "choice", "instructions": "Which team should handle this ticket?",
                "criteria": {"billing": "Payments and refunds", "shipping": "Delivery problems", "access": "Login and account access"}, "label": "billing"},
   "angry":    {"type": "noul",   "instructions": "Is the customer angry?", "label": false},
   "priority": {"type": "score",  "instructions": "How urgent is this ticket?", "criteria": ["low", "normal", "high"], "label": 1}}}
```

Choice 的 `label` 是选项名，Noul 是 `true` 或 `false`，Score 是等级的序号（从 0 开始）。留出 10–20% 做评测。

### 训练、评测、上线

```bash
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b \
    --epochs 2 --lr 2e-5 --batch 1 --accum 8 --dtype bf16 --checkpointing 1 --device cuda --out runs/mine

uv run python -m kev.benchmark --run runs/mine --data heldout.jsonl --out runs/mine-eval
uv run --extra serve python -m kev.serve --run runs/mine --port 8009
```

`--init_from` 是关键：它先加载已发布模型的适配器和决策头，再在它之上学你的领域。Kev 的文档记录了一个用户的教训：同一份数据，直接从基座微调，在 Kev 自己的评测集上只有 0.33（已发布模型是 0.84）；用 `--init_from` 则保住了 0.83，并在新领域上达到 0.88。

### 能期待什么

Kev 文档给的几个实测：

| 场景 | 微调前 | 微调后 |
| --- | --- | --- |
| 示例客服工作流的准确率 | 67.7% | 73.6% |
| 同上，5% 错误预算下可自动化的比例 | 34% | 48% |
| 5,219 条人工标注的金融投诉，留出集准确率 | 0.804 | 0.904 |

一次 Kev-4B 的训练在 H100 上大约花 1 美元。但也有提醒：只有 400 条数据时，增益落在噪声范围内——**先掂量数据量**。而且这些增益是"分布内"的，只说明模型学好了你的任务。

## 路线 B：蒸馏 Jev

JEV-9B 的思路最直接：把 Jev 1.13 的输出分布当老师。训练数据里约 49.8 万行是 Jev 真实的输出分布，损失是老师的分布与模型分布之间的 KL 散度，Score 题再加一项 RPS（有序概率的评分）。

它的结果很能说明问题：

- 与老师分布的 KL 散度约 0.019（0 表示完全相同），Choice 首选答案的一致率 90.2%。
- ECE 0.0007——毕竟它学的是老师的分布，连校准也一起学了过来。
- 但在带人工金标的独立基准上，它只有老师的 90%（0.694 对 0.769）。**学生学得再像，也越不过老师。**

代价与限制：需要大量调用闭源 API 来采集分布（是否允许，请自行确认服务条款）；只支持 2–16 个选项的 Choice 和 0–5 的 Score；老师升级后，学生不会自动跟上。

## 路线 C：从零训练，研究 RLCD 本身

想弄明白"RLCD 到底怎么运作"，看 Laya 的 [train.py](https://github.com/NandhaKishorM/laya/blob/main/laya/train.py) 里的 `rlcd_loss`。它的做法是：

1. 在 detach 后的 logits 上（不对它求梯度）加零均值的高斯噪声，标准差从 0.4 线性退火到 0.1，得到若干个"扰动后的分布"；
2. 每个样本用**恰当评分规则**打分作为奖励——对数分数加球面分数，Score 题再加 RPS；
3. 用 REINFORCE 更新，基线取组内均值（GRPO 风格）；
4. 外加一个软目标的交叉熵项作辅助。

同一个文件里也提供了普通的 `soft-ce` 损失作对照。官方的[微调 Notebook](https://github.com/NandhaKishorM/laya/blob/main/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb) 在 Kaggle 的两张 T4 上约 4–6 分钟就能跑完，是入门这类模型最便宜的方式。

如果想看工业界的做法，Cloudflare 关于 Clef 的描述最完整：主干训练用标签平滑交叉熵加 Brier 损失，RLCD 作为**次级**优化目标——给相邻的有序等级部分得分、奖励精确的记录输出，并加一个参考惩罚防止分布漂移。

:::tip[一个值得记住的对照实验]
datawhalechina 的 jev-cookbook 第十章用同一份数据、相同的切分和随机种子，对照了三种训练方式（单张 RTX 3090）：

| 方法 | 锁定测试集：交叉熵 / 准确率 |
| --- | --- |
| 基座（未微调） | 1.503 / 44.9%（dev 集） |
| 只训练决策头的监督训练 | 0.863 / 74.0% |
| LoRA 监督训练 | 0.939 / 82.4% |
| RLCD 式训练 | 1.945 / 82.6% |

RLCD 式的准确率最高，但交叉熵明显更差——它的概率输出和软标签匹配得并不好。作者的结论是：**不能只看准确率来判断概率质量。** 他们同时说明，这只是实验性实现，不是 Laya 上游 RLCD 的完整复现，且伪标签尚未经人工审核。
:::

## 决策数据怎么造

各家公开的数据构造方法，归纳起来有六种手法：

1. **对比对。** Nimble 的做法：写两条几乎一样的样例，只有一个相关事实不同，而这个不同正好翻转正确答案。总共只有 2,676 条，但每一条都逼模型关注真正起决定作用的那个细节。他们还做了一道"逐句删除"的检查，防止决定性证据从别处泄漏。
2. **排列增强。** Clef 对字段顺序、提示词、schema 结构做排列组合；Lev 在训练集里对选项做子采样、打乱，有时去掉描述；JEV-9B 对 30% 的样例做选项顺序增强。目的都是让模型不依赖某个固定的顺序——这也正好对应 Jev 被观察到的"偏向第一个选项"的问题。
3. **生成的规则与策略样例。** Kev 的训练集里有 896 条生成的策略样例，以及来自 60 种生成规则结构的 1,680 条样例——规则是事先写好的，答案由规则决定。
4. **弃权与"不可知"样例。** Lev 把一个问题和来自**另一个来源**的 `state` 配对，监督一个均匀分布，教模型在答不了时说"不知道"。Kev 的评测集里专门有一批"决定性证据被删掉"的记录，用来看模型会不会硬答。
5. **软标签。** JEV-9B 用老师的完整分布而不是只取 argmax；JevEmbed 的合成数据也带软目标。软标签保留了"次优选项有多接近"的信息。
6. **三分数据。** 训练集、校准集、测试集两两不相交，并且按来源分组隔离。Lev 的校准函数遇到名为测试集的切分会直接报错；Kev 的测试集每个发布版本只读一次。

## 评测怎么做

对决策模型，只报准确率是不够的。下面这几个指标要一起看：

| 指标 | 衡量什么 |
| --- | --- |
| 准确率 | 概率最高的那个答案对不对 |
| Brier 分数 | 预测分布离真相有多远，越低越好 |
| ECE | 置信度和准确率是否吻合 |
| 自动化率 | 在给定的错误预算下，能自动放行多少比例的决策 |
| 选项顺序翻转率 | 打乱选项后，首选答案会不会变 |
| 问题隔离 | 合并问和分开问，结果是否一致 |
| 与老师的 KL | 仅蒸馏场景：学生像不像老师 |

两个核心指标的定义：

**Brier 分数**：

$$
\mathcal{L}_{\text{Brier}}(\mathbf{p}, \mathbf{o}) = \sum_{k}\left(p_k - o_k\right)^2
$$

其中 $\mathbf{p}$ 是预测分布，$\mathbf{o}$ 是真实结果的 one-hot 向量。

**ECE（期望校准误差）**：

$$
\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}\,\left|\operatorname{acc}(b) - \operatorname{conf}(b)\right|
$$

把预测按置信度分成若干桶 $b$：$n_b$ 是桶里的样本数，$N$ 是总样本数，$\operatorname{acc}(b)$ 是桶内准确率，$\operatorname{conf}(b)$ 是桶内平均置信度。

"自动化率"可能是最贴近业务的一个。直观的理解是：按置信度从高到低放行决策，直到错误率触及预算（Kev 的报告口径是 5%），看能放行多少。它直接回答了"这个模型能替我干多少活"。

Kev 的评测工具把这些都打包好了，并且可以对任何一个 System One 端点运行，Jev 也包括在内。它的报告除了准确率、Brier、校准误差，还有选项顺序的变化、问题隔离，以及模型在"不可知"记录上仍然给出高置信度的比例。

### 可复现评测的六条纪律

jev-cookbook 第六章总结的六条规则，值得照抄进任何一份评测报告：

1. **冻结输入。** 锁定题集、选项、模型与 SDK 版本、指标代码，保存文件哈希。
2. **禁止静默兜底。** 固定提示词、重试与预算规则；服务报错就记报错，绝不悄悄换模型重试。
3. **自带参照基线。** 同时报告标签分布、常量预测、随机猜测的表现；小样本附上区间或多次重复。
4. **失败与费用全入账。** 解析失败、HTTP 错误一律记录；只要计费，就计入总成本。
5. **延迟拆口径。** 分开记录冷启动、预热后、端到端的延迟，报 p50 和 p95。
6. **切分调参与测试。** 模型选择、阈值和温度拟合都在校验集上完成，测试集只做最终的一次性报告。

他们还记录了一个真实的教训：2026 年 9 月的一次五模型快照里，没有任何一个模型跑满全部题目，有效覆盖率在 28% 到 60% 之间。只看"成功回答的那些题"的准确率，会得到 100% 这样的假象——**先看覆盖率，再看准确率。**

## 常见坑

- **从基座直接微调，而不是从一个现成的决策模型出发。** Kev 用户的那个 0.33 对 0.84，就是这么来的。
- **在测试集上拟合温度。** Lev 和 jev-cookbook 都把它列为红线。在测试集上调出来的校准看起来漂亮，但毫无意义。
- **微调伤及通用能力。** Kev 的文档提到，微调后日期计算曾明显变差，需要专门补数据才恢复。领域的增益是以通用性为代价的，要测。
- **单一温度有局限。** 温度缩放不能重排置信度，所以"错误预算下的自动化率"提升有限。Kev 的说法是：依赖阈值之前，先在自己的数据上测。
- **问题隔离不等于选项顺序无关。** 同一个问题内部的选项顺序仍然会影响答案，评测里要有这一项。
- **数据太少。** 几百条样本的微调，增益可能就在噪声里。

## 延伸阅读

- [Kev](https://github.com/jaredpalmer/kev)——训练、微调、评测、部署的完整流程；[模型卡](https://github.com/jaredpalmer/kev/tree/main/docs/model-cards)列出了每个阶段的训练数据与成本
- [How we trained Clef](https://blog.cloudflare.com/clef-decision-models)——Cloudflare 公开的训练方法
- [Lev 的训练文档](https://github.com/InterfazeAI/lev/blob/main/docs/TRAINING.md)——关于校准集与分桶温度拟合的详细讨论
- [Laya](https://github.com/NandhaKishorM/laya)、[JevEmbed](https://github.com/HITsz-TMG/JevEmbed)、[Nimble](https://github.com/bespokelabsai/nimble)——三种不同取向的开源实现
- [jev-cookbook](https://github.com/datawhalechina/jev-cookbook) 第六章（评测方法）与第十章（本地模型微调，含中文数据集构造）
- 上一篇：[推断的架构：Jev 内部长什么样](./jev-internals.md)；回看：[Jev 是怎么训练出来的](./training-pipeline.md)
