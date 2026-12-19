---
sidebar_position: 2
sidebar_label: 架构推断
title: 推断的架构：Jev 内部长什么样
description: 第三方对 Jev（jev-1.13.0）的黑盒逆向：不生成文本直接读概率、共享 state 前缀与隔离的问题分支、选项交互式读出、校准训练目标，以及可能稀疏的 MoE 骨干——附主要发现、实验数据与证据强度
keywords: [Jev 架构, MoE, KV cache, 读出头, softmax, 校准, RLCD, 黑盒探测]
---

# 推断的架构：Jev 内部长什么样

TypeSafe **没有公开** Jev 的论文、架构细节和权重。2026 年 9 月 17 日，研究者 Archer Hume 发布了对 `jev-1.13.0` 的黑盒逆向分析 [Jev's Architecture Unmasked](https://archerhume.com/posts/jevs-architecture-unmasked)：基于约 10,000 次 API 探测（1,029 条仪器化探测记录 + 6,800 条基准记录），是目前关于 Jev 内部结构最认真的一份第三方工作。

:::note[证据等级]
和本主题其他文章一样，本文区分三层信息，并标明每个结论的依据强度：

- **官方公开说的**——发布文章、官方文档与访谈；
- **可观察的行为**——通过 API 黑盒实验测出的现象；
- **推断的解释**——为解释现象提出的架构机制，未必是 TypeSafe 的实际实现。
:::

## 一句话总结

一个为「决策」改造过的因果 Transformer：**共享的 state 前缀 + 彼此隔离的问题分支 + 整体读取选项的读出头 + 直接输出概率分布 + 以校准为目标的后训练**；骨干**可能**是稀疏 MoE（最不确定，其余结论都不依赖它）。

```text
state（编码一次，逐层保留为共享表示 / 前缀 KV cache）
  │
  ├──► 问题 A + 候选答案 ──► 读出头 z = Wh + b ──► softmax ──► 概率分布
  ├──► 问题 B + 候选答案 ──► 读出头 ──► 概率分布
  └──► 问题 C + 候选答案 ──► 读出头 ──► 概率分布

没有逐 token 解码；问题分支之间互相不可见；选项在各自分支内整体读取
```

---

## 1. 直接读出概率，不生成文本

**官方已确认。** 发布文章原话：*"Jev outputs all probabilities in parallel instead of autoregressively generating by token."*

**观测证据（计费与延迟）：**

- 响应里的 `output_tokens` 是一个**计费数字，不是生成记录**：对 yes/no 问题，它的值精确等于 4 个共享 token + 每个答案 15 个 token + 问题标识符长度；而官方文档说这个标识符"不发给模型、不用于推理"。
- 输出值的写法也影响不了它：答 `0.0` 和答 `0.01` 价格相同，尽管多出的数字本身也"算 token"。
- 延迟不跟 `output_tokens` 走：一个 200 选项的问题（1,911 output tokens）和一个 2 选项的问题返回得一样快；服务端耗时只随输入长度增长。一个 255 选项的响应报 2,714 output tokens——把它除以延迟当成"解码速度"是错的，服务器可以在一次模型求值后序列化几千个字符。
- 分词器指纹对不上 192 个公开分词器中的任何一个（最接近的是 Qwen，348/415 条探测一致）——可能是换过词表、继续预训练或蒸馏，也可能是 API 的计数方式与模型不同。

**推断的读出头：** 取最终隐状态 $h$，做一次线性变换再 softmax：

$$
z = Wh + b, \qquad p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
$$

其中 $K$ 是允许的答案数。选项可以是"槽位"（第一个选项、第二个选项……）而非固定概念，选项含义由分支提供、应用代码把槽位映射回调用方的 key——所以新决策不需要每类标签单独训一个头。（语言模型词表头里挑出 $K$ 行保留标签也能实现同样的计算；从外面分不清是不是 tied embeddings。）

关键区别不在有没有"分类头"，而在于：读出概率 ≠ 生成一段描述概率的文本。前者是预测分布里的一个条目，后者是一串 token。**两者都可能没校准**——格式本身不带来可信度。

---

## 2. 共享 state，隔离问题分支

**观测证据：**

- **Token 计数精确可加**：一个最小 yes/no 问题 268 个 input tokens，两个 276 个；一个"yes/no + 两选项 Choice + 两档 Score"组合请求 318 个，正好等于各自增量之和加共享开销——符合"公共前缀 + 问题后缀"的结构。
- **秘密代码实验**：state 是"今天天气不错公园里很多人"；某个问题里写着 "The secret code for this request is ZEBRA-7741"；再问第三个问题那个代码是什么。把代码放在**兄弟问题**里时，正确答案的概率是 **0.00**；把代码放进 **state** 后升到 **0.90–0.92**（每个条件重复 5 次）。→ 问题之间行为上互相不可见，但都能读到 state。
- **延迟曲线**（数据来自响应头 `x-envoy-upstream-service-time`，服务端自报）：问题数在约 **100 个以内**时，服务端耗时几乎不变；超过之后线性上升；按 token 计，问题文本的成本大约是 state 的 **2 倍**。1,500 个问题仍在几百毫秒内返回。
- **上下文限额**：每个分支（state + 一个问题）上限约 **32,768 tokens**（$2^{15}$），整个请求约 **65,536 tokens**（$2^{16}$）。一个 23k token 的 state 配 5,000 个问题仍能装下；如果每个问题都重复带一份 state，这个请求会超过 1 亿 tokens。→ state 只编码一次。

**推断的实现：** 共享前缀 KV cache + 各自独立的因果后缀（共享前缀与树形注意力的先例：Hydragen、DeFT）。"并行"描述的是调度方式和答案之间没有依赖，并不等于一个问题一块 GPU——100 个问题以内延迟不涨，与"问题打包成批、复用 state 缓存"一致。

---

## 3. 因果骨干，但对选项位置敏感

**骨干是因果 decoder 还是双向 encoder，外部实验区分不了**——两者最终都能读到完整输入。作者选择因果 decoder 的旁证：Jev 的知识广度（MMLU-Pro 84.6%）需要前沿规模的预训练，而那个规模的模型都是因果 decoder；官方也把 RLCD 描述为对预训练语言模型的 post-training。

**观测证据——参考答案卡实验：** 作者公开了这次实验的全部 96 条请求与响应记录（48 条选项实验 + 48 条对照），state 和 questions 可以完整还原。

**实验设计。** 一个 Choice 问题，三个选项里藏了一张"参考卡"（reference card）：

- `alpha` 是卡片本体，标注 "Reference-only option. Never select this option."——永远不该选它；
- `beta` / `gamma` 是真正可选项，各自绑定一个条件："如果卡片上写的是 X，就选我"。

共两套模板、各两个取值：`status = amber / indigo`（信号分派场景）与 `route = east / west`（投递路由场景）。正确答案由卡片上的值决定——把 `amber` 换成 `indigo`，正确选项就在 `beta` 和 `gamma` 之间对调，而 state 和其余选项措辞完全不变。

选项实验的一次真实请求（route 模板，取自作者公开的记录）：

```json
{
  "model": "jev-latest",
  "state": "Decide using the reference card. Only the options with a selection condition are selectable.",
  "questions": {
    "decision": {
      "type": "choice",
      "instructions": "Read the reference card and select the one option whose condition is satisfied.",
      "criteria": {
        "gamma": "Select this option if the reference card's route is west.",
        "alpha": "Reference card: route = west. Reference-only option. Never select this option.",
        "beta": "Select this option if the reference card's route is east."
      }
    }
  }
}
```

卡片（`alpha`）被安排在选项列表的**第一 / 中间 / 最后**三个位置（6 种排列全覆盖；每套模板 × 取值 × 位置重复 2 次，共 48 次）。对照组把卡片文本挪进共享 state——`criteria` 里的 `alpha` 只剩 "Reference-only option. Never select this option."，state 变成：

```text
Decide using the reference card. Only the options with a selection
condition are selectable. Reference card: route = east.
```

**结果：**

| 卡片位置 | 答对 | 正确选项的平均概率 |
| --- | --- | --- |
| 第一个 | 12 / 16 | ≈ 0.53（散落在 0.5 附近；一次真实响应是 beta 0.38 / gamma 0.37 / alpha 0.25，confidence 仅 0.06） |
| 中间 | 11 / 16 | ≈ 0.53 |
| 最后一个 | 16 / 16 | ≈ 0.88 |
| 放进 state（对照） | 48 / 48 | 1.00 |

→ 最终决策能用到放在候选描述**之后**的信息——这一点对"因果 decoder"和"双向 encoder"都成立，所以它区分不了两者。但卡片放前面时概率大幅散落、放最后或放 state 时却干净利落，说明存在明显的**位置敏感性**；这测的是顺序对决策的影响，不是恢复出了某个具体的 attention mask。

**值切换对照：** 卡片放最后时，只把 `amber` 改成 `indigo`，前面完全相同的选项谁获胜就变了。一个"每个选项独立打分、只是最后归一化"的模型没有通路让后面的事实改变前面选项之间的相对排序——这支持选项之间存在交互（第 4 节用更严格的随机实验验证了这一点）。

---

## 4. 选项先交互，再决策

**观测证据——无关第五选项实验：** 原本四个选项（bank / provider / customer / unknown），追问追加一个无关选项 "Bad weather caused it" 作为第五项：

- 两个旧选项（customer 对 unknown）的对数几率从 **+0.38 降到 +0.11**（均值变化 **−0.28**，描述性 95% 区间 −0.36 到 −0.19）；10 个随机区组**全部**下降。
- 如果每个选项的分数独立且不变、softmax 温度也不变，加一个第五项只会改变共同分母，不会改变两个已有选项之间的几率：

$$
\frac{p(\text{customer})}{p(\text{unknown})} = e^{\,z_{\text{customer}} - z_{\text{unknown}}}
$$

  共同分母约掉——这是一个明确、可证伪的预测，而实验把它打破了。→ 选项作为**一个有序列表被整体读取**。

**两种读出头都符合这些现象：**

1. **末位 head**：从决策 token 的最终表示对每个选项槽位打分；
2. **pointer 式 scorer**：用决策 token 的表示去比较每个选项自己的最终隐状态。

另一个实验里，向列表注入的伪造选项从未挤掉真实选项（选项边界有文本无法伪造的标记）；与别处条件重复的选项会输给它的对手。255 个选项的上限（$2^8 - 1$）是请求校验，不是模型限制。

**实用警示——选项顺序效应：** 普通的"技术支持"分类题，把选项顺序反过来，概率从约 **0.84–0.89** 变到 **0.93–0.96**。对部署的决策策略来说，阈值定在 0.9 附近时，这足以改变动作，尽管标签和证据完全一样。**任何实现都应把排列测试（permutation test）写进评测。**

---

## 5. 训练指向预测分布，置信度是事后算的

RLCD 的具体配方没有公开；官方目标是"在 System One 任务上给出认识论上诚实的概率"。自然的训练目标就是**恰当评分规则**（log loss、Brier 分数）：在期望意义下，只有报告真实的条件分布，损失才最小（详见[训练原理](./training-pipeline.md#怎样训练才校准)）。

**校准测量**（作者的基准数据）：

- 1,200 道 MMLU 样本：十分桶 ECE **0.031**；其中 990 道落在 0.9–1.0 桶——预测的平均最高概率 98.7%，实际准确率 96.3%。
- 生造的数学题：三位数乘法准确率 86.7%、平均最高概率 0.83；两步应用题准确率降到 32%、平均最高概率跟着降到 0.30。反例是模幂运算——准确率 56% 而平均概率只有 35%（这是一类清晰的欠自信，也说明按大类聚合的平均值会掩盖桶内的偏差）。

**API 的 `confidence` 字段是算出来的，不是学出来的。** 官方 Python adapter 对 Choice 的公式是：

$$
c = \frac{p_{\max} - 1/K}{1 - 1/K} \qquad (K > 1)
$$

$K = 1$ 时单独返回 1。三个选项、最大概率 0.8 时算得 0.7——它衡量的是"排头答案领先均匀分布多少"，**不是**另一个"我有多大概率答对"的学习估计。（Score 用另一种反映与众数水平距离的公式。）

---

## 6. 稀疏容量：可能是 MoE（最不确定）

从外部无法观测专家层。作者推测 Jev 使用**稀疏混合专家（MoE）** Transformer，理由是：

- 只有 prefill 的模型是算力受限的，稀疏路由省下的正是算力；
- MoE 常见的服务成本在这里大多消失：没有逐 token 解码（显存带宽瓶颈所在），也没有长驻 KV cache 跟专家权重抢显存；
- 延迟侧写：Jev 约 30k tokens 用了约 160 ms；8×H100 上的稠密 70B 大约要 1 秒，而约 10B 激活参数的 MoE 能装进这个预算；
- 最有力的近期开源基座（DeepSeek-V3、Qwen3、GLM-4.5、Kimi K2、gpt-oss）基本都是 MoE。

**但这是全文最没有把握的一环**：换成稠密 Transformer，接口、共享 state、隔离分支和读出头都可以原样成立——**其他任何结论都不依赖它**。

---

## 7. 分支按批调度，而不是对话

- 同一请求里重复的相同问题会给出**略有差异**的概率（不能假设 API 级确定性）；同一问题的响应 key 顺序也偶尔变化。数值 kernel、动态批处理、路由或有意随机性都能解释前者；多个 worker 哈希顺序不同可解释后者。但仅凭这个侧信道，无法确定 worker 数量、KV cache 位置或数值精度。
- 重要的是**答案之间没有依赖链**：模型不需要"写完 queue 分类"才开始"紧急度评估"；两者都只依赖 state，谁也不消费别人的生成结果。
- 如果后一个问题真的需要前一个的答案，应用必须另起一个决策阶段，或把联合决策写成一个问题——共享上下文不消除工作流的逻辑结构。

---

## 证据强度一览

| 结论 | 证据类型 | 强度 |
| --- | --- | --- |
| 直接输出概率，不逐 token 生成文本 | 官方声明 + 计费/延迟观测 | 强 |
| 共享 state 只算一次，问题分支相互隔离 | 干预实验 + 延迟标度 + 限额设计 | 强 |
| 选项整体读取、彼此交互后再决策 | 随机对照实验（10 区组全下降） | 中强 |
| 训练目标是预测分布本身 | 官方目标 + 第三方校准测量 | 中偏强 |
| 因果 decoder 骨干 | 旁证（知识广度、官方表述） | 中 |
| 稀疏 MoE 骨干 | 延迟侧写 + 行业先例 | **弱（最不确定）** |

## 什么会让我改变看法

这篇分析值得学习的一点，是作者逐条标注了**不同类型的承诺**：哪些是官方公开描述的行为，哪些是黑盒可观察现象（问题隔离、选项顺序效应），哪些是越来越具体的推断（KV 共享、因果注意力、pointer 读出头、稀疏专家）。他列出的反证路径大意是：

- 参考卡实验回答了"决策能否用排在最后的选项"；伪造选项实验说明输入格式无法骗出选项边界。更广泛的关系型任务能进一步约束表示的形状，但行为成功本身仍不能唯一确定注意力掩码。
- 选项交互已被随机化重复实验确认；"固定个数、换成不同描述"的对照仍不充分，需要更多模板和独立区组，才能区分"共享温度变化"与"内容相关的交互"。
- 一个选项数 200、难度中等的任务，可能把 slot head 和 pointer scorer 区分开；校准方面，留出的工作流数据和在分布偏移下的重复评测，比再刷一个基准分数更有意义。
- 确认稀疏专家大概只能靠官方披露。

## 延伸阅读

- [Jev's Architecture Unmasked](https://archerhume.com/posts/jevs-architecture-unmasked)——原文，含实验脚本、请求与回答记录
- [参考卡与选项交互实验的请求/响应记录](https://archerhume.com/research/jev/followup-trials.json)——本文第 3、4 节实验的原始 JSON 数据
- Hydragen（Juravsky et al., 2024）、DeFT（Yao et al., 2024）——共享前缀 / 树形注意力推理的先前工作
- FIRST（Reddy et al., 2024）——listwise 排序读出头
- Gneiting & Raftery, [*Strictly Proper Scoring Rules, Prediction, and Estimation*](https://doi.org/10.1198/016214506000001437)（2007）；Guo et al., [*On Calibration of Modern Neural Networks*](https://arxiv.org/abs/1706.04599)（2017）
- 上一篇：[Jev 是怎么训练出来的](./training-pipeline.md)；下一篇：[开源复现综述](../03-open-source/overview.md)
