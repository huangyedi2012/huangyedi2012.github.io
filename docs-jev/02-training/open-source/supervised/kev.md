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
| 基座 | Qwen3.5（0.8B / 4B / 9B，`-Base` 版）；27B 为 Qwen3.8-27B post-trained 发布版（非 `-Base`） |
| 训练 | 0.8B / 4B / 9B：主干冻结，**LoRA r16 α32**（覆盖 attention / MLP / DeltaNet 投影，可训练参数 0.8B 11.3M / 4B 33.8M / 9B 45.4M）+ 从零训练的指针头；27B v2：`--full_ft 1` 全量微调，训完与上一代 v1（LoRA adapter 版）按 0.85 / 0.15 权重平均 |
| 数据 | 0.8B–9B 共用基础集 `decision-v7` 12,576 条（10 个公开分类数据集各 1,000 条 + 896 条生成策略最小对 + 1,680 条规则样例），再接 2–3 个短微调阶段；27B 单独走 145,840 条语料的全量微调 |
| 损失 | 各问题选项上的交叉熵（带 soft targets 时用 soft targets） |
| 校准 | 每个检查点拟合一个温度（最小化 NLL；温度不改变 argmax） |
| 结果 | 27B transfer-v4 locked test **0.889**（Jev 0.857）；4B 微调单张 H100 约 56 分钟 |
| 榜单 | 27B **=15**（同组含 Jev 1.13 参照）· Full 59.56 / Public 56.69；9B v2 =33 · Full 40.91 |

下文按五步展开：先讲**架构**——输入格式、打包、块因果掩码与指针头；再讲**损失函数**怎么设计；然后是**训练数据**；再分两条训练路线——**0.8B–9B 的 LoRA 配方**与 **27B 的全量微调**；最后是评测结果与可复制的微调步骤。

## 架构

Kev 是一个只做判断的决策模型：prefill-only（只做前缀前向，不逐 token 生成），读入一条 state 和若干类型化问题，**一次前向**给每个问题打分——把每个选项的 `</opt>` 隐状态与问题的 `<decide>` 隐状态打分后 softmax。27B 是 64 层混合架构（48 Gated DeltaNet + 16 full attention）。各型号出厂温度：0.8B T=2.35 / 4B T=2.41 / 9B T=2.19 / 27B T=1.32。

0.8B / 4B / 9B 训练时**骨干全程冻结**，只更新一个 rank-16 LoRA adapter 与从零训练的指针头——发布的检查点就是「adapter + `head.pt`」的形态，`kev.serve` 在加载阶段把 adapter 合并进基座；27B 例外，骨干每个权重都参与训练。可训练参数、目标模块与阶段划分见下文「0.8B–9B 怎么训练」。

### 输入与输出：state 加类型化问题

模型的输入是 state（待判断的文本）加任意多个命名问题，每个问题三种类型之一：`choice`（多选一，1–255 个具名选项）、`noul`（是/否）、`score`（1–255 个有序等级）。训练样本就是 API 请求体加上标签，一行一个 JSON：

```json
{
  "state": "我看到两笔 #4411 的扣款……",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this ticket?",
      "criteria": {
        "billing": "Payments and refunds",
        "shipping": "Delivery problems",
        "other": null
      },
      "label": "billing"
    },
    "angry": {
      "type": "noul",
      "instructions": "Is the customer angry?",
      "label": false
    },
    "priority": {
      "type": "score",
      "criteria": [
        "low",
        "normal",
        "high"
      ],
      "label": 2
    }
  }
}
```

标签规则：Choice 填选项名，Noul 填 true/false，Score 填等级序号（从 0 起）。训练与在线服务共用同一套记录转换逻辑，不存在两套数据格式。

### 打包与块因果掩码

一条记录被编码成**单个 token 序列**：先是 `<state>` 与 state 正文，然后按问题顺序依次拼接每个问题的分支——`<q>`、指令、每个选项（`<opt> 选项 </opt>`）、最后是 `<decide>`。第二个问题在序列里紧接在第一个问题分支之后；多个问题「共享 state、互不可见」靠的是下面的掩码，而不是 token 的位置。五个分隔符复用 Qwen 已有的特殊 token（不新增 embedding），调用方正文里的特殊标记会先被改写再分词，选项边界无法用文本伪造。

![Kev 的记录打包：同一条 token 序列由 state 前缀和按顺序拼接的两个问题分支配成，seg 0 对应 state，seg 1 / seg 2 对应两个问题分支](/img/kev-packing.svg)

编码时每个 token 还带两个辅助字段：

- `seg`：整数段号——state 段全部为 0，第 k 个问题从 `<q>` 到 `<decide>` 的整条分支（指令 + 全部选项 + `<decide>`）全部为 k；
- 位置 id：每个问题分支开头都从 state 末尾重新计数，使每个问题看到的 state 位置与单独提问逐位一致。

块因果掩码只由 `seg` 和因果性生成：对 query 位置 i 和 key 位置 j，允许注意当且仅当

$$
\text{allow}(i,j) \iff j \le i \ \wedge\ \big(\mathrm{seg}_j = 0 \ \lor\ \mathrm{seg}_j = \mathrm{seg}_i\big)
$$

公式可读作：位置 i 可以注意位置 j，**当且仅当** j 不在 i 之后（$j \le i$），**并且**（位置 j 属于 state 段 $\mathrm{seg}_j = 0$，**或者**位置 j 与位置 i 在同一个问题分支 $\mathrm{seg}_j = \mathrm{seg}_i$）。其中 $\iff$ 表示「当且仅当」，$\wedge$ 表示逻辑「且」，$\vee$ 表示逻辑「或」，$\mathrm{seg}_j$、$\mathrm{seg}_i$ 分别是位置 j、i 的段号。

![Kev 的块因果掩码：示例 state 5 token、分支 1 6 token、分支 2 4 token；允许格按 key 所在段着色——蓝为 state 段、绿为分支 1 段、橙为分支 2 段，灰格为屏蔽](/img/kev-block-mask.svg)

图中示例的 state 有 5 个 token、分支 1 有 6 个、分支 2 有 4 个，允许格的颜色 = key 所在的段：蓝 = state 段（三个段的行都能读），绿 = 分支 1 段、橙 = 分支 2 段（只有本分支行的因果下三角），灰格为屏蔽。state 行只能看到自己和之前的 state token；每个问题分支的每一行都能看到全部 5 个 state token，再加上本分支中位于它之前的 token；不同分支之间互相屏蔽。实现时在允许处填 0、禁止处填 −∞，得到加性掩码；batch 右侧补齐的 padding 不属于任何段，真实 token 永远看不到它。

掩码决定每个位置能看到什么；模型只取主干、没有词表输出头，从不生成文本，最终预测由下面的轻量读出层给出。

### 指针头：一次前向读出全部答案

指针头（PointerHead）是从零训练的轻量读出层：`<decide>` 的最终隐状态充当问题汇总（查询），每个选项 `</opt>` 的最终隐状态充当该选项的汇总表示（键）。两者各经过一个线性投影（默认指针维度 $d_p = 256$），再做双线性点积，给每个选项一个分数：

![Kev 的指针头结构：decide 隐状态经 W_q 投影作为查询，各选项 /opt 隐状态经 W_k 投影作为键，双线性点积后除以 sqrt(d_p) 得到每个选项的分数 z_i](/img/kev-pointer-head.svg)

$$
z_i = \frac{(W_k h_i)^\top (W_q h_{\text{decide}})}{\sqrt{d_p}}, \qquad p = \operatorname{softmax}\!\left(\frac{z}{T}\right), \quad d_p = 256
$$

各符号的形状如下（$d$ 为主干隐藏维度，$d_p = 256$ 为指针头维度，$K$ 为选项个数）：

| 符号 | 形状 | 含义 |
| --- | --- | --- |
| $h_i$ | $[d]$ | 第 $i$ 个选项结尾 `</opt>` 的最终隐状态 |
| $h_{\text{decide}}$ | $[d]$ | `<decide>` 的最终隐状态（问题汇总） |
| $h_{\text{opts}}$ | $[K,d]$ | 该问题的 $K$ 个选项隐状态 $h_i$ 堆叠 |
| $W_k$ | $[d_p,d]$ | 键投影，$h_i \mapsto k_i = W_k h_i \in \mathbb{R}^{d_p}$ |
| $W_q$ | $[d_p,d]$ | 查询投影，$h_{\text{decide}} \mapsto q = W_q h_{\text{decide}} \in \mathbb{R}^{d_p}$ |
| $k_i$ | $[d_p]$ | 第 $i$ 个选项的键表示 |
| $q$ | $[d_p]$ | 问题的查询表示 |
| $z_i$ | 标量（共 $K$ 个） | $z_i = k_i^\top q / \sqrt{d_p}$，每个选项一个分数 |

两个线性层实际各带一个 $[d_p]$ 的偏置（公式中省略），所有问题和选项共用同一对 $W_k$、$W_q$，只有输入的隐状态不同。$d_p$ 是指针头的内部投影维度（读出层的容量），不是选项数量的上限：选项数 $K$ 可以大于也可以小于 256，指针头只是把每个选项独立投影到 $d_p$ 维后各算一个标量分数，softmax 在这 $K$ 个分数上归一化。$d_p$ 会随检查点保存，加载或续训时需与 `--head_dim` 一致。式中除以 $\sqrt{d_p} = \sqrt{256} = 16$ 是 scaled dot-product 的常规缩放：两个 $d_p$ 维向量的点积方差随维度线性增长，不缩放会让分数随维度变大、softmax 饱和、梯度变小。$d_p$ 是由 `--head_dim` 控制的指针头维度（默认 256），独立于主干隐藏维度。指针头从头训练，可用 `--head_lr` 单独设学习率；它给每次请求中调用方给出的每个选项打分，而不是从固定词表里挑类别。

![Kev 指针头的 softmax：每个选项的分数 z 除以温度 T 后经 softmax 得到概率 p，示例两个选项为 0.99 和 0.01](/img/kev-pointer-softmax.svg)

温度 $T$ 训练时恒为 1，发布前在开发集上拟合并随检查点发布，只影响概率校准、不改变 argmax。

推理与混合骨干的实现还有两点等价形式：

- **共享前缀缓存**：推理时先把 state 编码一次并缓存，问题分支从缓存继续，与训练里的共享前缀形式精确等价；
- **混合骨干逐行**：Qwen3.5 的 Gated DeltaNet 层无法执行块因果掩码，改为逐问题一行；开启共享前缀后 state 只前向一次、梯度仍会回传，与逐行形式等价。

指针头给出每个选项的分数和概率；训练时这些概率如何被监督，见下一节。

:::note[与架构推断的对应]
[Archer Hume 的架构推断](/jev/training/jev-internals)中的三个组件在 Kev 里各有对应：**块因果掩码** = "共享 state、隔离分支"；**row form / 共享前缀** = "state 编码一次"；**指针头** = 他比较的两种读出设计中的 pointer-style scorer。Kev 是把那份架构推断变成可运行代码的第一个完整实现。
:::

## 损失函数：交叉熵为核，修正项按需开启

> 标签平滑、Brier 分数、Focal Loss、Ranked Probability Score、KL 辅助损失与温度校准的背景和直觉，见 LLM 训练主题的损失函数专题：[交叉熵与 KL 散度](/llm-training/loss-functions/cross-entropy)、[标签平滑](/llm-training/loss-functions/label-smoothing)、[Brier 分数](/llm-training/loss-functions/brier-score)、[Focal Loss](/llm-training/loss-functions/focal-loss)、[Ranked Probability Score](/llm-training/loss-functions/ranked-probability-score)、[KL 辅助损失](/llm-training/loss-functions/auxiliary-kl)、[温度缩放与 ECE](/llm-training/loss-functions/calibration)。

### 核心损失：每个问题选项上的交叉熵

核心是每个问题选项上的交叉熵，对一条记录取问题平均：

$$
\mathcal{L}_{\text{record}}
= \frac{1}{Q}\sum_{q=1}^{Q}\mathcal{L}^{(q)}_{\text{CE}},
\qquad
\mathcal{L}^{(q)}_{\text{CE}} = -\log p_\theta(y_q)
$$

这里 $y_q$ 是问题 $q$ 正确选项的类别下标，数学上等价于 $K$ 个选项上的 one-hot 目标；实现上直接把类别下标交给交叉熵，只有 Brier 项会显式构造 one-hot。带软目标时（如「不可知」的均匀分布）改用软目标交叉熵，$t_{q,k}$ 不一定非要是 one-hot：

$$
\mathcal{L}^{(q)}_{\text{soft}} = -\sum_{k=1}^{K} t_{q,k}\log p_\theta(k)
$$

此时已有的软目标不受 `--label_smoothing` 影响。

训练时一条源记录可能对应多个样本变体（variant），例如开启 none 最小对时额外生成的兄弟样本；损失对每个变体先算自身的问题平均，再按积累组里的**源记录数**归一，因此 none 最小对产生的兄弟样本不会膨胀权重。

### 修饰项：标签平滑 / Brier / Focal（互斥）

有三类**互斥**的 CE 修饰项——源码强制一次最多开一个：

**标签平滑**（`--label_smoothing ε`）：把硬标签目标改成平滑分布，只作用于硬标签：

$$
\tilde{o}_{q,k} = (1-\varepsilon)\,o_{q,k} + \frac{\varepsilon}{K},
\qquad
\mathcal{L}^{(q)}_{\text{LS}} = -\sum_{k=1}^{K}\tilde{o}_{q,k}\log p_\theta(k)
$$

**Brier 项**（`--brier_w λ_B`）：在交叉熵上再加一项概率平方误差，其中 $o_{q,k}$ 为 one-hot 目标：

$$
\mathcal{L}^{(q)}_{\text{Brier}}
= \mathcal{L}^{(q)}_{\text{CE}}
+ \lambda_B\sum_{k=1}^{K}\big(p_\theta(k)-o_{q,k}\big)^2
$$

**Focal 项**（`--focal_gamma γ`）：用正确选项的概率 $p_\theta(y_q)$ 对交叉熵加权：

$$
\mathcal{L}^{(q)}_{\text{focal}}
= \big(1-p_\theta(y_q)\big)^{\gamma}\,\mathcal{L}^{(q)}_{\text{CE}}
$$

Score 题还可叠加 **ranked probability score**（`--ord_w`）。其中 $c$ 是等级切分点，$\mathbb{1}[\cdot]$ 为指示函数：

$$
\mathcal{L}^{(q)}_{\text{ord}}
= \frac{\lambda_{\text{ord}}}{K-1}
\sum_{c=1}^{K-1}
\left(\sum_{k=1}^{c}p_\theta(k)-\mathbb{1}[y_q\le c]\right)^2
$$

### 辅助损失：锚定与排列 KL（默认关闭）

除了上面的修饰项与 RPS，还有两个默认关闭的辅助损失，用来约束模型不要偏离冻结基座、或对选项顺序过于敏感：

#### 锚定损失（`--anchor_w λ_a`，默认关闭）

锚定损失只在同时给出 `--anchor` JSON 与 `--anchor_w > 0` 时启用。JSON 里保存的是冻结基座在训练集每个问题上通过 next-token 字母概率读出的 zero-shot 分布，按记录、问题和选项键索引，因此能和训练时的选项重排自动对齐。

对当前记录里命中锚点的问题，取教师分布 $t$（对齐到当前选项键后裁剪最小概率并归一化），计算教师到学生的 KL 散度：

$$
\mathcal{L}^{(q)}_{\text{anchor}}
= D_{\mathrm{KL}}\!\left(t \;\|\; p_\theta^{(q)}\right)
= \sum_{k=1}^{K} t_k \log\frac{t_k}{p_\theta(k)}
$$

一条样本变体内对所有命中锚点的问题取平均，再乘权重 $\lambda_a$ 加入总损失。如果当前选项集合与教师不一致（例如增强时插入或移除了 none 选项），这道题直接跳过；`--anchor_sources` 可限制只对指定来源做锚定。它约束微调后的分布不要偏离冻结基座已有的 zero-shot 判断。

#### 排列 KL（`--perm_kl λ_perm`，默认关闭）

启用 `--perm_kl > 0` 后，每个 epoch 以 `--perm_frac`（默认 0.3）的概率抽取包含至少一个「$K\ge 3$ 的 Choice 题」的记录，构造一份选项重排后的副本：所有满足条件的 Choice 题都重新排列选项并同步更新标签，原记录和重排副本各做一次前向。

比较时把重排副本的预测概率映射回原选项顺序，得到 $p_1$（原顺序）和 $p_2$（重排后对齐）：

$$
\mathcal{L}_{\text{perm}}
= \frac{1}{2}\Big(D_{\mathrm{KL}}(p_1\,\|\,p_2) + D_{\mathrm{KL}}(p_2\,\|\,p_1)\Big)
= \frac{1}{2}\sum_{k=1}^{K}\big(p_1(k)-p_2(k)\big)\log\frac{p_1(k)}{p_2(k)}
$$

对一条被抽中的记录，先对所有 $K\ge 3$ 的 Choice 题求平均，再乘权重 $\lambda_{\text{perm}}$（即 `--perm_kl`）加入总损失。两个分布对应同一个问题和同一组选项，只是选项顺序不同；对称 KL 直接惩罚模型对选项顺序的敏感性。这个损失需要额外一次前向，因此不能与 `--row_budget` 或 `--pass_tokens_max` 同时开启。

以上修饰项与辅助损失都是代码提供的开关，供自己实验用；官方发布配方一个都没开（见下文配方节）。接下来先看训练数据，再分两条路线讲实际训练：0.8B–9B 的 LoRA 配方与 27B 的全量微调。

## 训练数据：decision-v7 与生成套件

三个小型号（0.8B / 4B / 9B）共用一套训练数据：主干是 `decision-v7`，基础配方之后的微调阶段再引入日期生成记录与 documents / skills / devtools 三套数据；27B 语料的「Kev 语料」部分也以这些数据为基础（其专属的 145,840 条语料见下文「27B 怎么训练」）。

### 主训练集 decision-v7

主训练集是冻结套件里的 `decision-v7`，共 12,576 条，套件文件在仓库 [evals/v7/decision-v7](https://github.com/jaredpalmer/kev/tree/main/evals/v7/decision-v7)（大文件从 [HF 镜像 jaredpalmer/kev-suites](https://huggingface.co/datasets/jaredpalmer/kev-suites) 下载）。其中 10 个公开源各取 1,000 条、保留原生标签：

| 数据集 | 任务 | 链接 |
| --- | --- | --- |
| banking77 | 银行客服意图（77 类） | [legacy-datasets/banking77](https://huggingface.co/datasets/legacy-datasets/banking77) |
| BoolQ | 是/否问答 | [google/boolq](https://huggingface.co/datasets/google/boolq) |
| AG News | 新闻分类（4 类） | [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news) |
| MultiNLI | 自然语言推理（3 类） | [nyu-mll/multi_nli](https://huggingface.co/datasets/nyu-mll/multi_nli) |
| SST-5 | 情感五级 | [SetFit/sst5](https://huggingface.co/datasets/SetFit/sst5) |
| Yelp Review Full | 评论星级（5 类） | [Yelp/yelp_review_full](https://huggingface.co/datasets/Yelp/yelp_review_full) |
| TREC | 问题类型（6 类） | [CogComp/trec](https://huggingface.co/datasets/CogComp/trec) |
| DBpedia-14 | 维基百科主题（14 类） | [fancyzhx/dbpedia_14](https://huggingface.co/datasets/fancyzhx/dbpedia_14) |
| Amazon Reviews Multi（英文） | 电商评论星级 | [SetFit/amazon_reviews_multi_en](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) |
| IMDB | 影评情感（2 类） | [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb) |

另有两类合成样例，由仓库里的生成器代码产出（[kev/contrastive.py](https://github.com/jaredpalmer/kev/blob/main/kev/contrastive.py) / [kev/composition.py](https://github.com/jaredpalmer/kev/blob/main/kev/composition.py)），标签由代码计算、全程无模型参与：

- **896 条策略样例**（`legacy_policy`）：一段政策加三四句案例，标签是案例中显式事实的纯函数——缺必要事实就是「不可判定」。8 个参数化模板家族（退货窗口、报销门槛、年龄资格、数量上限、保修索赔、SLA 响应、滞纳金、批量折扣）各出 56 对、每对 2 条：同一案例只改一句话使标签翻转，兄弟样本各落在阈值一侧。样本过两道质检才保留——**消融**（删掉证据句，标签必须变「不可判定」）和**不变性**（删掉填充句，标签必须不动）。8 个家族恰好覆盖三种题型；模型卡的「9 个模板家族」多出的 deadline（逾期三档）留作评测、不进训练。
- **1,680 条规则样例**（`compositional`）：随机采 60 个逻辑结构（and / or / not / unless / if 的 2–4 叶子组合树，排除与评测形状同构、含 De Morgan 等价的候选），每个结构 7 组 × 每组 4 条 = 1,680。每组是一对「相关」最小对（只改一个决定性事实 → 标签翻转）加一对「无关」对（只改永不影响结果的诱饵字段 → 标签不动）；事实值刻意取在阈值附近制造近似样本。同一棵逻辑树用 5 种措辞渲染，训练只用 4 种、第 5 种锁定给测试；标签由三值逻辑求值器算出，每条附「证书」并逐组复核。

### 微调阶段的数据套件

基础配方之后的微调阶段引入以下数据，都随仓库分发、带 sha256 清单：

- **日期与缺失证据**（[night2](https://github.com/jaredpalmer/kev/tree/main/evals/night2)）：1,425 条生成记录——900 条带日期策略题（明文日期、天数句、`date_facts` 字段三种形态）、255 条删除决定性证据配均匀目标（教模型「不可知」弃权）、270 条完整对照。
- **`documents-v1`**（[仓库目录](https://github.com/jaredpalmer/kev/tree/main/evals/documents-v1)）：5,219 条 CFPB 消费者金融投诉叙述，来源 [davidheineman/consumer-finance-complaints-large](https://huggingface.co/datasets/davidheineman/consumer-finance-complaints-large)（美国政府作品），最长约 7k token、共 7,488 个问题；标签只在两个开源教师都与投诉人自述一致时保留。
- **`hard-v1`**（[仓库目录](https://github.com/jaredpalmer/kev/tree/main/evals/hard-v1)）：6,000 条，7 个技能家族——带例外与子限额的长政策、给定优先级下的权衡、概率与期望值、多跳推理、日期与算术、评判给出的答案、缺失事实弃权；代码打标，训练用模板 0–3、测试集换模板。
- **`devtools-v1`**（[仓库目录](https://github.com/jaredpalmer/kev/tree/main/evals/devtools-v1)）：5,320 条，来自 [CodeReviewer](https://zenodo.org/records/6900648) / [CommitPackFT](https://huggingface.co/datasets/bigcode/commitpackft) / [FlakeFlagger](https://zenodo.org/records/4450723) / [Aegis 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) 四个公开源，各带原生标签；When2Call 与提示注入两个 eval-only 源不进训练。

### 数据增强：形状随机化与最小对

记录进入模型前，每个 epoch 都会重新抽取一层增强。公开数据会先被随机套上一层「真实 API 调用」的状态外壳，同一段文本可能以四种形态出现：

| 形态 | 占比 | state 的写法（示意） |
| --- | --- | --- |
| 纯文本 | 68% | `"我看到两笔 #4411 的扣款……"` |
| document 对象 | 15% | `{"document": "我看到两笔 #4411 的扣款……"}` |
| ticket 对象 | 10% | `{"ticket": {"channel": "email", "body": "我看到两笔 #4411 的扣款……"}}` |
| 消息列表 | 7% | `[{"role": "customer", "content": "我看到两笔 #4411 的扣款……"}]` |

`channel` 随机取 email / chat / web form，正文仍是原始文本；进入模型前，字段名会被保留并展平成 `document: …`、`ticket: / channel: / body:`、`- role: customer / content: …` 这样的文本。同理，15% 的指令会写成带 `question` + `focus` 的对象（focus 如 "Use only the information given."），30% 的选项描述留空、10% 包成 `{"what": 描述}`。这些只是给同一段信息换 JSON 外壳，并不增加新信息——目的是让模型对 schema 形状鲁棒，而不是只认一种模板。

Choice 题的增强每个 epoch 重新抽取：

| 概率 | 操作 |
| --- | --- |
| 恒定 | **选项顺序随机排列**（键不携带信息） |
| 0.10 | 加入 "None of the above" **作为正确答案**——真实选项被移除 |
| 0.12 | 加入 none 作为**错误干扰项** |
| 0.15 | 加入完全无关的干扰项（坏天气、紫色、煎饼、报税） |

none 措辞有 13 种变体——第一版训练真的学到过"这种措辞 ⇒ 选它"的捷径。为此还构造了 none 最小对：同一 state 渲染两次，唯一差异是真实选项是否还在列表里（none 一次错、一次对），迫使模型只能靠"证据是否匹配某个选项"作答。发布配方以 `--p_none_pair 0.25` 开启：约四分之一的 Choice 记录每个 epoch 会额外产出一对这样的兄弟样本。带软目标的样例（如"不可知"的均匀分布）只做选项排列——插入或移除选项会改变软目标的含义。

## 0.8B–9B 怎么训练：LoRA 配方与多阶段配方

三个小型号共享同一套配方：主干全程冻结，只训一个 rank-16 LoRA adapter 和从零开始的指针头；差别只在学习率、回放量与阶段数。数据构成与增强见上一节「训练数据」，本节拆解发布配方：每个阶段用什么数据、什么设置、多少时长。

### 发布配方：四个训练阶段（以 Kev-9B v2 为例）

训练器是通用的；发布模型实际走的是一条**多阶段配方**，每个阶段都从上一阶段的检查点经 `--init_from` 暖启动——与你在自己数据上微调是同一条路径。Kev-9B v2 的模型卡列出了全部四步：

| 阶段 | 数据 | 设置 |
| --- | --- | --- |
| 1. 基础配方 | `decision-v7` 12,576 条 | 2 epochs，LoRA r16 α32，LR 5e-5<br />有效 batch 8（4×2 累积），bf16 autocast + 梯度检查点<br />none 最小对比例 0.25<br />H100（时长未披露） |
| 2. 日期与缺失证据 | night2 生成记录 1,425 条（构成见上文「训练数据」） | 1 epoch，LR 2e-5，回放 2,000 条 v7<br />H100（时长未披露）<br />训到这里就是 9B v1 |
| 3. 文档与技能（合并） | `documents-v1` + `hard-v1` + `devtools-v1` 共 16,539 条（构成见上文「训练数据」） | 1 epoch，LR 2e-5，回放 10,000 条<br />batch 2×4，seed 1，共 3,318 个 optimizer step<br />state ≤7,552 token<br />2.6 小时 H200（峰值 74.1 GB） |
| 4. 校准 | 648 题留出数据（都从未参与训练）：<br />transfer-r3 校准切分 448 题 + MMLU-Pro 200 题 | 只拟合温度 T=2.19（最小化 NLL）<br />不动权重 |

所有阶段共用一套公共设置：

- 优化器：AdamW（weight decay 0.01、梯度裁剪 1.0）+ OneCycle（10% warmup）
- 训练上下文：state ≤384 / 分支 ≤1024 / 整条 ≤2048 token，超出直接丢弃并打印数量

4B 与 0.8B 的阶段划分和参数略有不同：

- **4B**：「文档」「技能」拆成两个阶段——文档：回放 2,000 条，43 分钟 H200；技能：回放 4,000 条，seed 1，共 1,915 个 optimizer step，1.4 小时 H200（峰值 47.7 GB）
- **0.8B**：与 9B 一样合并文档与技能，但基础配方用 LR 1e-4（9B / 4B 是 5e-5）、阶段 2 用 LR 4e-5（9B / 4B 是 2e-5）；合并阶段回放 6,000 条、共 2,818 步、52 分钟 H200（峰值 23.9 GB）
- **9B v1 与 v2**：合并阶段自 v2（2026-09-30）起才加入，v1 训到阶段 2 为止
- **校准池随版本演进**：4B / 0.8B 在自己训练语料的发行行（`decision-v7` 开发行 1,264 题）上拟合温度；9B v2 与 27B v2 改在从未训练过的留出数据上拟合——项目的新规则已不再允许用训练分布的发行行拟合新发布

各型号官方给出的训练账单（时长均为模型卡口径）：

| 型号 | 基础配方 | 日期与缺失证据 | 文档 / 技能 | 全量微调（仅 27B） |
| --- | --- | --- | --- | --- |
| 0.8B | 约 20 分钟（H100） | 9 分钟（H100） | 52 分钟（H200，峰值 23.9 GB） | – |
| 4B | 56 分钟（H100，峰值 24.6 GB） | 9 分钟（H100） | 文档 43 分钟 + 技能 1.4 小时（H200，峰值 47.7 GB） | – |
| 9B | H100（时长未披露） | H100（时长未披露） | 2.6 小时（H200，峰值 74.1 GB） | – |
| 27B | – | – | – | 8 张 H200 × 16.2 小时 = 129 GPU 小时（不含重启与评测） |

四个型号以 **Kev 1.0** 一起发布（4B / 0.8B 于 2026-09-24，9B v2 与 27B v2 于 2026-09-30）：Kev 1.0 本身不训练任何新东西，只是把检查点、评测套件与服务代码固定下来，供下一代对比。两个贯穿配方的设计：

- **回放防遗忘**：每个后续阶段都掺入一定量 `decision-v7` 记录（9B v2：阶段 2 回放 2,000 条、阶段 3 回放 10,000 条；4B 是 2,000 / 2,000 / 4,000 条）——这正是 `--data` + `--replay` 机制在官方配方中的用法（见「自己动手微调」的「三个数据入口」）；
- **发布模型只用纯 CE**：README 原话 "The released models don't use the optional `--perm_kl` or `--ord_w` losses"——「损失函数」一节所有 CE 修饰项与辅助损失都是代码提供、供自己实验的开关，官方发布配方一个都没开。

## 27B 怎么训练：全量微调 145,840 条语料

27B 不走上面的 LoRA 配方，而是对 Qwen3.8-27B（Qwen 的 post-trained 发布版，其自身训练数据未知）做**一个 epoch 的全量微调**：语料共 **145,840 条记录、337,130 个问题**，state 最长 32,768 token；数据本体不公开，只有清单公开（仓库里的 [evals/sft-v2-r22/manifest.json](https://github.com/jaredpalmer/kev/blob/main/evals/sft-v2-r22/manifest.json)）。构成如下：

> **版本关系**：全量微调是 **v2**（2026-09-30 发布、Kev 1.0 里的现役版本）的做法；它的上一代 **v1** 是同一个基座上的 rank-16 LoRA adapter 版（T=1.38，Hub 标签 `v1-lora`）。v1 并没有退场——它既是下面语料表「Kev 语料」的来源（78,786 条就是 v1 当年的全部训练数据），也是训后权重平均的第二个「父模型」，且仍以 `v1-lora` 标签独立发布。

| 成分 | 条数 | 内容与标签 |
| --- | --- | --- |
| Kev 语料 | 78,786 | 27B v1（LoRA 版）的全部训练数据：10 个公开分类数据集、生成策略与规则样例、日期算术与缺失证据、埋点长文；hard-v1 / devtools-v1 / documents-v1 训练分区（构成见上文「训练数据」）；24 个公开数据集（每个封顶 500 条）；7 个生成家族（长文档、工具路由、检索、意图、rubric 评判、弃权、数值推理） |
| 授权任务家族 | 24,000 | 公开多任务集合中 119 个授权可商用的任务家族，原生标签；家族名单未公开 |
| 长状态 | 3,200 | Kev 语料的 state 嵌入 8k–32k token 的文档，标签原样继承 |
| 长文档 | 7,617 | 代码拼装的文档，标签由代码计算 |
| 域外决策 | 7,312 | 跨领域生成的决策样例 |
| 语气 | 7,544 | 同一段文本写成冷静 / 沮丧 / 愤怒的最小对 |
| 提示注入 | 2,699 | 识别间接提示注入（防御向） |
| Agent 会话 | 4,875 | 对代码生成的 agent 会话日志提问 |
| PII | 4,152 | 对代码插入的个人数据分类（全部虚构） |
| 接地 | 5,655 | 判断断言是否被文档支持 |

生成文本与标签来自代码或开源权重模型（GLM-5.3、DeepSeek-V4-Pro、Inkling、Mistral Large 3、gpt-oss-120b、MiMo-V2.6-Pro）；投诉标签由开源模型给出，再经闭源裁判过滤与仲裁。24 个封顶公开数据集的完整清单以 HF datasets 标签的形式逐条列在 [27B 模型卡](https://huggingface.co/jaredpalmer/kev-27b)的 metadata 里，其中四个是 share-alike 授权：[ARC](https://huggingface.co/datasets/allenai/ai2_arc)、[HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa)、[Natural Questions](https://huggingface.co/datasets/sentence-transformers/natural-questions)、[SNLI](https://huggingface.co/datasets/stanfordnlp/snli)。训前有一道**污染筛查**：每条记录比对 102 个评测分区（76,549 条参照项），命中精确字符串匹配、8-gram Jaccard 相似度 > 0.2 或包含度 ≥ 0.5 之一即剔除——共删掉 6,388 条。

训练配置：

- **硬件与并行**：8 张 H200，FSDP2
- **优化器**：AdamW（β 0.9 / 0.999，weight decay 0.01），bf16 骨干 + fp32 master 权重
- **学习率**：backbone 2e-6 / 指针头 1e-4，OneCycle（10% warmup），梯度裁剪 1.0
- **批量与步数**：每个 optimizer step 128 条记录（每卡 8 × 累积 2），共 1,140 步，seed 0
- **增强**：state ≤8,192 token 的 Choice 记录按 1/4 比例产 none 最小对
- **损失与前向**：每个问题选项上的交叉熵（数据带软目标时用软目标）；每个 state 只前向一次，问题分支从它继续
- **时长**：16.2 小时训完（129 GPU 小时，不含重启与评测）

训后两步：

- **权重平均**：与 v1 的 LoRA 版按 **0.85 / 0.15** 混合——每个骨干张量取 0.85 × 微调权重 + 0.15 × v1 权重（v1 的 adapter 先合并进基座），fp32 里算完一次舍入到 bf16，指针头保留微调侧的；比例在 6 组候选（0.85 / 0.70 / 0.50 × 两种头）里按开发集选出，平均本身约 6 分钟 CPU
- **温度校准**：在 648 题留出数据上拟合 T=1.32——transfer-r3 校准切分 448 题（QNLI / SciQ / TweetEval-offensive / PAWS / MMLU / Emotion 加两个留出生成策略家族）+ MMLU-Pro 200 题，两个父模型都没在这批数据上训练过，拟合前还核对过与训练语料无重叠

这笔开销的得失（相对 v1）：

- **得**：技能 + 工具 + 文档测试集 +8.9 pp；留出任务家族 +5.3 pp；长文档可用长度验证到 65,536 token
- **失**：短文本 out-of-domain 略降（transfer-v4 locked test 0.8887 对 v1 的 0.8963）；长合同准确率 −1.6 pp，校准明显变差（CUAD ECE 0.053 对 v1 的 0.007）

## 评测

评测从三个层面看：锁定测试集上的决策准确率、温度校准前后的概率校准，以及社区榜单位置。

- transfer-v4 locked test：0.8B 0.697 → 4B 0.838 → 9B 0.852 → **27B 0.889**（Jev 0.857）；
- 9B 校准后 ECE（期望校准误差）0.103→0.041，高置信错误（confident errors）8.2%→2.4%；
- Community Decision Index：27B 52.3（Jev 54.0）。

各型号出厂温度见开头概览表；ECE、温度缩放与校准的更多说明见[温度缩放与 ECE](/llm-training/loss-functions/calibration)。

## 自己动手微调

想在自己的数据上试一遍，可以按「准备数据 → 训练 → 评测 → 启动服务」的流程走。数据格式就是上文「输入与输出」：API 请求体加标签，每个问题多一个 `label`（Choice 是选项名、Noul 是 true/false、Score 是等级序号），留出 10–20% 做评测。

下面三条命令依次完成训练、在留出集上评测和启动本地服务：

```bash
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b \
    --epochs 2 --lr 2e-5 --batch 1 --accum 8 --dtype bf16 --checkpointing 1 --device cuda --out runs/mine

uv run python -m kev.benchmark --run runs/mine --data heldout.jsonl --out runs/mine-eval
uv run --extra serve python -m kev.serve --run runs/mine --port 8009
```

`--init_from` 是关键：先加载已发布模型的 LoRA 适配器和指针头，再在它之上学你的领域——官方发布配方的后续阶段也是这样衔接的（9B v2 的阶段 3 就从阶段 2 的检查点暖启动）。Kev 文档记录的教训：同一份数据，从基座直接微调只有 0.33（已发布模型 0.84）；用 `--init_from` 保住 0.83，新领域 0.88。

### 三个数据入口

上面命令里的 `--data` 是三种取数入口之一。`kev.train` 在代码层面支持三种取数方式——注意这是**训练器的输入选项，不是官方发布模型的数据来源**（发布模型只走第一种「冻结套件」：阶段 1 用 v7，阶段 2–4 各用 night2 / documents-v1 / hard-v1 + devtools-v1 套件加 v7 回放）。三者产出的样本格式完全一致（见上文「输入与输出」），都会进入同一套编码、增强与损失计算：

| 数据入口 | 怎么触发 | 作用 | 内容 |
| --- | --- | --- | --- |
| 冻结套件 | `--suite` | 官方发布模型实际走的路径；也是复现的主训练集 | 冻结的训练分区（v7 共 12,576 条），涵盖全部可训练公开源与合成策略数据；带 sha256 校验、基座版本 pin 与训练/评测来源清单 |
| 现场构建 | 默认（两者都不给） | 冒烟测试 / 数据消融 | 按 seed 从 6 个核心公开源各采 1,000 条当场生成，不依赖套件 |
| 自有 JSONL | `--data` | 领域适配 / delta 微调 | 自己的带标签请求，可带软目标；通常配合 `--init_from` 从发布权重暖启动 |

默认按「自有数据 → 套件 → 现场构建」的优先级只走一条路径；唯一的混合情形是 `--data` 配合 `--replay N`：在自有数据之外，从套件训练分区按 seed 抽 N 条掺入，避免 delta 微调忘掉原有配方（同时要给 `--suite`）。如果 `--data` 与 `--suite` 同时给但不加 `--replay`，仍然只训练自有记录，套件只提供清单、基座 pin 与来源校验。

选定路径后统一做上下文长度过滤、评测源禁入检查和可选的数据配比消融，再进入每个 epoch 的洗牌与增强。防污染是硬约束：eval-only 源（MMLU、emotion、tweet_offensive、qnli、paws、sciq）一旦出现在训练集，训练函数**直接报错**——MMLU 被永久列为知识探针，不靠自觉。

### 训练工程：排程、显存与可复现

- **变长记录排程**：按长度均衡 micro-batch（SFT 语料上关键路径从 4.3× 压到 1.4× 真实 token），也可限制单次前向的 token 上限、或把"长 state × 多问题"的记录按问题拆成多次前向，避免长样例撑爆显存；
- **LoRA（默认路径）**：不加 `--full_ft` 时骨干冻结，只更新 LoRA 与指针头——rank 默认 16（`--lora`）、缩放 α=32，目标模块按模型 config 自动选取（可用 `--lora_targets` 覆盖），在 Qwen3.5 这类混合骨干上覆盖 attention、MLP **和 Gated DeltaNet 投影**（可训练参数 0.8B 11.3M / 4B 33.8M / 9B 45.4M）；检查点只保存 adapter + `head.pt` + tokenizer，服务加载时再合并进基座；
- **全量微调**（`--full_ft 1`）：bf16 权重 + fp32 master 权重（单卡 master 放主存，多卡 FSDP2）——发布的 27B 走的就是这条路径，语料与完整配置见上文「27B 怎么训练」；
- **优化器与上下文**：默认值即官方配方所用（AdamW + OneCycle 10% warmup、梯度裁剪 1.0；state ≤384 / 分支 ≤1024 / 整条 ≤2048，超出丢弃并打印数量）；指针头可用 `--head_lr` 单独设学习率（27B 配方：backbone 2e-6、head 1e-4），线上服务上限则是 64k state + 8k 分支；
- **可复现**：检查点附带训练配置（全部参数、套件 sha256、基座 pin）。

Kev 文档给的实测：

| 场景 | 微调前 | 微调后 |
| --- | --- | --- |
| 示例客服工作流准确率 | 67.7% | 73.6% |
| 5% 错误预算下可自动化比例 | 34% | 48% |
| 5,219 条金融投诉留出集准确率 | 0.804 | 0.904 |

一次 Kev-4B 训练在 H100 上约 1 美元。提醒：只有 400 条数据时增益落在噪声里——**先掂量数据量**；这些增益是"分布内"的。

## 部署

```bash
git clone https://github.com/jaredpalmer/kev.git && cd kev
uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

:::warning[别装错包]
`pip install kev` 装的是另一个毫不相关的包（一个 2016 年的 ORM）。Kev 没有发布到 PyPI，按上面的方式从源码安装。
:::

官方建议**从 Kev-4B 开始**：显卡更大就上 9B，有 80 GB 显存且要最准的 Kev 就上 27B，体积比准确率重要时用 0.8B。0.8B 可以在任意 4 GB 显卡或任意 Apple Silicon Mac 上跑；4B 需要 32 GB 的 Mac。支持 CUDA 和 Apple Silicon（通过 MLX）。不想装东西可以先在 [Hugging Face Space](https://huggingface.co/spaces/jaredpalmer/kev) 里试。两种检查点形态在加载时的处理不同：0.8B–9B 的 adapter 会被合并进基座（这一步会短暂多占一份权重内存），27B 的 51 GB 全量 bf16 权重则原样加载、无需合并。

## 原文

- [Kev 仓库](https://github.com/jaredpalmer/kev)
- [模型卡](https://github.com/jaredpalmer/kev/tree/main/docs/model-cards)——每个阶段的训练数据与成本；Kev-4B 的逐阶段配方与全部评测数字见 [HF 模型卡](https://huggingface.co/jaredpalmer/kev-4b)
- 微调插件：ms-swift 已接入（`--model_type kev`，`scoring`；adapter-only 仓库需 `KEV_HEAD` 指向 `head.pt`）——[Decision 最佳实践](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md)。与官方方法的关系：pointer head（q/k 投影、d_p=256、fp32）与核心 CE 完全同构，前向用官方自己声明的"逐行等价形式"（一题一行、普通因果，等价于块因果掩码）；但只实现了纯 CE——标签平滑 / Brier / Focal / RPS 修饰项与 anchor / perm-KL 两个辅助损失均未接入，数据增强是框架通用四开关而非 none 最小对那套，且 27B 全量微调路径未接入（仅 0.8B / 4B / 9B LoRA）
