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
| 训练 | 0.8B / 4B / 9B：主干冻结，**LoRA r16 α32**（覆盖 attention / MLP / DeltaNet 投影，4B 共 33.8M 可训练参数）+ 从零训练的指针头；27B：`--full_ft 1` 全量微调，训完与早先 adapter 版按 0.85 / 0.15 权重平均 |
| 数据 | 共享基础集 `decision-v7`（1 万条公开数据 + 896 条生成策略样例 + 1,680 条规则样例） |
| 损失 | 各问题选项上的交叉熵（带 soft targets 时用 soft targets） |
| 校准 | 每个检查点拟合一个温度（最小化 NLL；温度不改变 argmax） |
| 结果 | 27B transfer-v4 locked test **0.889**（Jev 0.857）；4B 微调单张 H100 约 56 分钟 |
| 榜单 | 27B **=15**（同组含 Jev 1.13 参照）· Full 59.56 / Public 56.69；9B v2 =33 · Full 40.91 |

下文先给出架构速览，再按训练主线展开「实现细节」，最后给出评测结果与可复制的微调步骤。

## 架构

prefill-only（只做前缀前向，不逐 token 生成）+ **pointer head**：把每个选项的 `</opt>` 隐状态与问题的 `<decide>` 隐状态打分后 softmax（打包与读出细节见下文「模型结构」）。27B 是 64 层混合架构（48 Gated DeltaNet + 16 full attention）。各型号出厂温度：0.8B T=2.35 / 4B T=2.41 / 9B T=2.19 / 27B T=1.32。

0.8B / 4B / 9B 训练时**骨干全程冻结**，只更新一个 rank-16 LoRA adapter 与从零训练的指针头——发布的检查点就是「adapter + `head.pt`」的形态，`kev.serve` 在加载阶段把 adapter 合并进基座；27B 例外，骨干每个权重都参与训练。可训练参数、目标模块与阶段划分见下文「训练工程」与「发布配方」。

## 实现细节：从训练入口到损失

本节基于官方开源仓库 jaredpalmer/kev（Apache-2.0）。训练主线可以压缩成三步：取数 → 编码成训练样本 → 前向打分、求损并反向更新。下面按三步展开：先看**取数**（样本格式、三个训练来源、数据增强），再看**编码与打分**（记录打包、块因果掩码、指针头），最后看**损失与训练工程**。

### 样本格式：带标签的 API 请求

训练样本就是 API 请求体加上标签，一行一个 JSON：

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

### 三个训练来源

样本格式统一后，接下来看训练数据从哪里来。Kev 支持三个训练来源，产出的样本格式完全一致，都会进入同一套编码、增强与损失计算，区别只在数据来源和用途：

| 来源 | 怎么触发 | 作用 | 内容 |
| --- | --- | --- | --- |
| 冻结套件 | `--suite` | 官方研究与复现用的主训练集 | 冻结的训练分区（v7 共 12,576 条），涵盖全部可训练公开源与合成策略数据；带 sha256 校验、基座版本 pin 与训练/评测来源清单 |
| 现场构建 | 默认（两者都不给） | 冒烟测试 / 数据消融 | 按 seed 从 6 个核心公开源各采 1,000 条当场生成，不依赖套件 |
| 自有 JSONL | `--data` | 领域适配 / delta 微调 | 自己的带标签请求，可带软目标；通常配合 `--init_from` 从发布权重暖启动 |

默认按「自有数据 → 套件 → 现场构建」的优先级只走一条路径；唯一的混合情形是 `--data` 配合 `--replay N`：在自有数据之外，从套件训练分区按 seed 抽 N 条掺入，避免 delta 微调忘掉原有配方（同时要给 `--suite`）。如果 `--data` 与 `--suite` 同时给但不加 `--replay`，仍然只训练自有记录，套件只提供清单、基座 pin 与来源校验。

选定路径后统一做上下文长度过滤、评测源禁入检查和可选的数据配比消融，再进入每个 epoch 的洗牌与增强。防污染是硬约束：eval-only 源（MMLU、emotion、tweet_offensive、qnli、paws、sciq）一旦出现在训练集，训练函数**直接报错**——MMLU 被永久列为知识探针，不靠自觉。

来源选定后，记录还会在进入模型前经过每个 epoch 重新抽取的增强。

### 数据增强：形状随机化与最小对

公开数据会先被随机套上一层「真实 API 调用」的状态外壳，同一段文本可能以四种形态出现：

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

none 措辞有 13 种变体——第一版训练真的学到过"这种措辞 ⇒ 选它"的捷径。为此还构造了 none 最小对：同一 state 渲染两次，唯一差异是真实选项是否还在列表里（none 一次错、一次对），迫使模型只能靠"证据是否匹配某个选项"作答。带软目标的样例（如"不可知"的均匀分布）只做选项排列——插入或移除选项会改变软目标的含义。

数据准备好后，下一步是把记录编码成模型输入：先打包成单条 token 序列，再叠加掩码隔离问题，最后由指针头读出分数。

### 模型结构：打包、块因果掩码与指针头

打包时，一条记录被编码成**单个 token 序列**：先是 `<state>` 与 state 正文，然后按问题顺序依次拼接每个问题的分支——`<q>`、指令、每个选项（`<opt> 选项 </opt>`）、最后是 `<decide>`。第二个问题在序列里紧接在第一个问题分支之后；多个问题「共享 state、互不可见」靠的是下面的掩码，而不是 token 的位置。五个分隔符复用 Qwen 已有的特殊 token（不新增 embedding），调用方正文里的特殊标记会先被改写再分词，选项边界无法用文本伪造。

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

指针头给出每个选项的分数和概率，接下来看它们如何进入损失函数。

### 损失函数：交叉熵为核，修正项按需开启

> 标签平滑、Brier 分数、Focal Loss、Ranked Probability Score、KL 辅助损失与温度校准的背景和直觉，见 LLM 训练主题的损失函数专题：[交叉熵与 KL 散度](/llm-training/loss-functions/cross-entropy)、[标签平滑](/llm-training/loss-functions/label-smoothing)、[Brier 分数](/llm-training/loss-functions/brier-score)、[Focal Loss](/llm-training/loss-functions/focal-loss)、[Ranked Probability Score](/llm-training/loss-functions/ranked-probability-score)、[KL 辅助损失](/llm-training/loss-functions/auxiliary-kl)、[温度缩放与 ECE](/llm-training/loss-functions/calibration)。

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

除了上面的 CE 修饰项与 RPS，还有两个默认关闭的辅助损失，用来约束模型不要偏离冻结基座、或对选项顺序过于敏感：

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

损失项定义完后，最后看训练工程：排程、显存与可复现。

### 训练工程：排程、显存与可复现

- **变长记录排程**：按长度均衡 micro-batch（SFT 语料上关键路径从 4.3× 压到 1.4× 真实 token），也可限制单次前向的 token 上限、或把"长 state × 多问题"的记录按问题拆成多次前向，避免长样例撑爆显存；
- **LoRA 微调（默认路径）**：`kev.train` 不加 `--full_ft` 时骨干冻结，只更新 LoRA 与指针头——rank 默认 16（`--lora`）、缩放 α=32，目标模块按模型 config 自动选取（可用 `--lora_targets` 覆盖），在 Qwen3.5 这类混合骨干上覆盖 attention、MLP **和 Gated DeltaNet 投影**（4B 共 33.8M 可训练参数）；检查点只保存 adapter + `head.pt` + tokenizer，服务加载时再合并进基座；
- **全量微调**（`--full_ft 1`）：bf16 权重 + fp32 master 权重（单卡 master 放主存，多卡 FSDP2）；发布的 27B 走的就是这条路径（129 GPU-hours，8 张 H200），训完还与早先 adapter 版的 27B 按 0.85 / 0.15 权重平均；
- **优化器与上下文**：AdamW（weight decay 0.01、梯度裁剪 1.0）+ OneCycle（10% warmup），指针头可单独设学习率（27B：backbone 2e-6、head 1e-4）；训练上下文默认 state ≤384 / 分支 ≤1024 / 整条 ≤2048 token，超出丢弃并打印数量，线上上限则是 64k state + 8k 分支；
- **可复现**：检查点附带训练配置（全部参数、套件 sha256、基座 pin）。

### 发布配方：五个训练阶段（以 Kev-4B 为例）

训练器是通用的；发布模型实际走的是一条**多阶段配方**，每个阶段都从上一阶段的检查点经 `--init_from` 暖启动——与你在自己数据上微调是同一条路径。Kev-4B 的模型卡列出了全部五步：

| 阶段 | 数据 | 设置 |
| --- | --- | --- |
| 1. 基础配方 | `decision-v7` 12,576 条 | 2 epochs，LoRA r16 α32，LR 5e-5（0.8B 是 1e-4），有效 batch 8（4×2 累积），bf16 autocast + 梯度检查点，seed 2；约 56 分钟单张 H100（峰值 24.6 GB） |
| 2. 日期与缺失证据 | 1,425 条生成记录（900 条带日期策略题、255 条删除决定性证据配均匀目标、270 条完整对照） | 1 epoch，LR 2e-5，回放 2,000 条 v7；9 分钟 H100 |
| 3. 真实文档 | `documents-v1` 训练分区：5,219 条 CFPB 投诉叙述（最长约 7k token，共 7,488 个问题） | 1 epoch，LR 2e-5，回放 2,000 条，batch 2×4，state ≤7,552 token；43 分钟 H200 |
| 4. 技能 | `hard-v1` 6,000 条 + `devtools-v1` 5,320 条合训 | 1 epoch，LR 2e-5，回放 4,000 条，seed 1，共 1,915 个 optimizer step，state ≤7,552 token；1.4 小时 H200（峰值 47.7 GB） |
| 5. 校准 | 阶段 4 试验的 `decision-v7` 开发行（1,264 题） | 只拟合温度 T=2.41（最小化 NLL），不动权重 |

0.8B 与 9B 走同样的阶段划分（9B 的文档与技能阶段自 v2 起才加入）。两个贯穿配方的设计：

- **回放防遗忘**：阶段 2–4 各掺入 2,000 / 2,000 / 4,000 条 `decision-v7` 记录——这正是「三个训练来源」里 `--data` + `--replay` 机制在官方配方中的用法；
- **发布模型只用纯 CE**：README 原话 "The released models don't use the optional `--perm_kl` or `--ord_w` losses"——上一节所有 CE 修饰项与辅助损失都是代码提供、供自己实验的开关，官方发布配方一个都没开。

:::note[与架构推断的对应]
[Archer Hume 的架构推断](/jev/training/jev-internals)中的三个组件在 Kev 里各有对应：**块因果掩码** = "共享 state、隔离分支"；**row form / 共享前缀** = "state 编码一次"；**指针头** = 他比较的两种读出设计中的 pointer-style scorer。Kev 是把那份架构推断变成可运行代码的第一个完整实现。
:::

实现细节到此为止，下面回到结果层面看评测。

## 评测

评测从三个层面看：锁定测试集上的决策准确率、温度校准前后的概率校准，以及社区榜单位置。

- transfer-v4 locked test：0.8B 0.697 → 4B 0.838 → 9B 0.852 → **27B 0.889**（Jev 0.857）；
- 9B 校准后 ECE（期望校准误差）0.103→0.041，高置信错误（confident errors）8.2%→2.4%；
- Community Decision Index：27B 52.3（Jev 54.0）。

各型号出厂温度见开头概览表；ECE、温度缩放与校准的更多说明见[温度缩放与 ECE](/llm-training/loss-functions/calibration)。

## 自己动手微调

想在自己的数据上试一遍，可以按「准备数据 → 训练 → 评测 → 启动服务」的流程走。数据格式就是上文「样本格式」：API 请求体加标签，每个问题多一个 `label`（Choice 是选项名、Noul 是 true/false、Score 是等级序号），留出 10–20% 做评测。

下面三条命令依次完成训练、在留出集上评测和启动本地服务：

```bash
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b \
    --epochs 2 --lr 2e-5 --batch 1 --accum 8 --dtype bf16 --checkpointing 1 --device cuda --out runs/mine

uv run python -m kev.benchmark --run runs/mine --data heldout.jsonl --out runs/mine-eval
uv run --extra serve python -m kev.serve --run runs/mine --port 8009
```

`--init_from` 是关键：先加载已发布模型的 LoRA 适配器和指针头，再在它之上学你的领域——官方五阶段配方里阶段 2–4 也是这样衔接的。Kev 文档记录的教训：同一份数据，从基座直接微调只有 0.33（已发布模型 0.84）；用 `--init_from` 保住 0.83，新领域 0.88。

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
