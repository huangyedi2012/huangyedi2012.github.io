---
sidebar_position: 1
title: 预训练
description: 从海量无标注语料到基座模型——NTP 目标、数据流水线（采集/清洗/去重/配比/课程）、分词器与压缩率、扩展定律（Chinchilla 与过训练）、训练配方与预训练期评估
keywords: [预训练, pretraining, next token prediction, 数据流水线, 去重, MinHash, data mixture, 课程学习, 分词器, BPE, Chinchilla, scaling law, WSD, 退火]
---

# 预训练：从海量语料到基座模型

:::note[位置]
前置：[Transformer 架构](/llm-basics/transformer)。模型怎么摊到几千张卡上，见[分布式训练专题](./distributed-training/overview.md)；预训练完之后的事见[微调与对齐专题](./fine-tuning/overview.md)。本篇回答：**训练一个基座模型，喂什么数据、怎么处理、按什么配方跑、怎么知道跑得好**。
:::

## 目标：下一个 token 预测

自监督任务：数据既是输入也是标签。对长度为 N 的语料：

$$
\mathcal{L} = -\frac{1}{N}\sum_{t=1}^{N} \log p_\theta\!\left(x_t \mid x_{<t}\right)
$$

不需要人工标注——互联网本身就是标签。这一个目标，加上足够的数据与算力，涌现出语法、知识、代码与推理的全部底层能力。预训练结束时得到**基座模型（base model）**：会续写世界，但还不会当助手（下一步见[微调与对齐](./fine-tuning/overview.md)）。损失函数的机制（交叉熵 / 负对数似然）见[损失函数专题](./loss-functions/cross-entropy.md)。

## 数据流水线：决定模型的上限

模型的上限由数据决定。一条网页从爬下来到能进训练集，要过七道工序：

![预训练数据流水线：① 采集（网页/代码/书籍/论文/多语言）→ ② 清洗与解析（去 HTML 样板抽正文）→ ③ 质量过滤（启发式规则 + 分类器打分）→ ④ 去重（精确 hash + MinHash 模糊去重）→ ⑤ 敏感处理（毒性/PII/版权）→ ⑥ 数据配比（data mixture：代码/数学/多语言上采样）→ ⑦ 课程与分阶段（中后期高质量权重 + 退火数据），最终进入训练循环](/img/pretraining-data-pipeline.svg)

### 采集

网页（Common Crawl 这类快照是主力）、代码（GitHub）、书籍、论文、百科、多语言语料。采集时就要记录**来源与许可证**——版权问题没法事后补救。

### 清洗与解析

从 HTML 里抽正文（去导航、广告、样板），修编码，丢乱码页。这一步的质量天花板直接决定语料质量——后面所有工序都是在"抽出来的正文"上做文章。

### 质量过滤

两条路线并用：

- **启发式规则**：文档长度、符号/词数比、重复行比例、停用词覆盖率（Gopher / Llama 系的公开规则集是常见起点）；
- **模型打分**：训练一个小分类器（fastText / 小 BERT）预测"这段文本像不像维基百科"，或用高质量小语料与网页之间的困惑度差做过滤。

过滤太狠会伤多样性——每条规则都要抽查被丢掉的样本。

### 去重

- **精确去重**：URL / 整段 hash；
- **模糊去重**：MinHash + LSH 找近似重复文档。

重复的代价是双重的：浪费算力 + 促进记忆（背下网络模板）。但**少量重复无害甚至有益**——高质量数据跨 epoch 两三次是常态，要避免的是同一篇文档被爬了几十遍。

### 敏感处理

毒性分类器过滤，PII（邮箱 / 电话 / 证件号）识别与脱敏，版权与 robots 说明归档。

### 数据配比（data mixture）

世界不是均匀的，要**显式上采样**：代码与数学提升推理与结构化输出，多语言按目标市场配，百科与书籍补知识密度。配比决策靠**小规模消融**——在 1B 级模型上跑几组配比，对比下游 benchmark，再放大到主力规模。直接在主力规模上试错太贵。

### 课程与分阶段

预训练不是一条直线：中后期**提高高质量与知识密集数据的权重**；最后一个阶段用最高质量数据做**退火**（annealing，见训练配方）；长上下文能力通常在中后期的独立阶段扩展。

## 分词器：把世界压进 token

- 主流是 **BPE**（字节对编码）：高频子串合并进词表。词表大小 3 万 ~ 25 万+（Llama 3 是 128K 的 tiktoken BPE）；
- **字节回退**（byte fallback）：任何 UTF-8 字节序列都能编码，不存在 OOV；
- **压缩率就是钱**：同样的书，token 数越少，训练与推理越便宜。英文平均 1 token ≈ 4 字符；大词表对中文与代码更友好（切得更整）；
- 数字与代码的切分策略（逐位切 vs 整数合并）会实际影响算术与代码能力。

## 扩展定律：算力怎么花

[综述](./distributed-training/overview.md)里已经有 $C \approx 6ND$。给定算力，$N$ 与 $D$ 怎么分：

- **Kaplan**（2020）：把预算优先砸给更大的模型；
- **Chinchilla**（2022）：修正——模型与数据要**同比例**扩，经验值 $D \approx 20N$（70B 模型"该"配 1.4T token）；
- **推理优先的过训练**：Chinchilla 最优是"训练算力最优"，不是"总拥有成本最优"。Llama 3 把 8B 训了 **15T token**（约为 Chinchilla 建议值的百倍）——训练贵一次，推理便宜千万次。这是当代小模型能打的基础。

这笔账的完整版本（Kaplan vs Chinchilla 的来龙去脉、数据受限与重复、涌现争论）见 [Scaling Law](/llm-basics/scaling-law)。

## 训练配方

| 项 | 常见做法 |
| --- | --- |
| 批大小 | 百万 ~ 千万 token 级，训练中后段放大 |
| 学习率 | 峰值随模型变小（8B 量级 ≈ 3e-4），warmup 数百 ~ 数千步 |
| 调度 | cosine 衰减到峰值的 ~10%；或 WSD（warmup-stable-decay，稳定段可自由延长，退火点即产出可用 checkpoint） |
| 梯度裁剪 | clip = 1.0 |
| 精度 | BF16 混合精度（FP32 主权重与优化器状态，见[显存账本](./distributed-training/overview.md)） |
| 算子 | FlashAttention、激活重计算（见[工程实践](./distributed-training/practice.md)） |
| 数据顺序 | 退火阶段换入最高质量数据 |

配方表里每一项背后的机制——梯度裁剪在防什么、优化器状态为什么占 12 字节/参见[梯度与优化器专题](./gradient-optimizer/overview.md)；warmup 在躲什么、cosine 与 WSD 怎么取舍见[学习率调度与 warmup](./gradient-optimizer/lr-schedule.md)。

大规模怎么把这些摊到几千张卡上（DP/TP/PP/EP、MFU、loss spike 的处理），见[分布式训练专题](./distributed-training/overview.md)。

## 预训练期的工程实践

- **checkpoint 与恢复**：一次跑几周，节点故障是常态。定期保存（模型 / 优化器 / 数据游标），恢复要能精确续上数据位置；
- **loss spike**：长跑中会出现损失突刺——多半是坏数据批次或数值问题。处理：跳过坏批次，或回滚到 spike 前的 checkpoint、换数据重跑（Llama 3 的做法）；
- **训练中评估**：held-out 困惑度（各数据来源分开看）+ 一组小 benchmark 定期跑。监控的不是"loss 降没降"，而是"能力涨没涨"；
- **中期阶段 / continued pretraining**：主体预训练后常有独立阶段——长上下文扩展（配 CP 与长序列数据）、知识密集数据退火、多语言强化。

## 常见坑

- 只堆 token 不清洗：脏数据的上限低，洗过的 1T 常胜过没洗的 3T；
- 去重做过头：多样性受损、长尾知识丢失；
- 配比拍脑袋：不跑小规模消融就直接定 mixture；
- 评测集污染：benchmark 原题混进预训练语料，分数虚高且不可信；
- 忽略分词器：压缩率差，同样的知识多花 20% token 预算；
- 退火数据当普通数据用：最高质量的数据要留在最后阶段。

## 延伸阅读

- Training Compute-Optimal LLMs（Chinchilla，Hoffmann et al., 2022）
- Scaling Laws for Neural Language Models（Kaplan et al., 2020）
- The Llama 3 Herd of Models（Meta, 2024）——数据管线、配比与 loss spike 处理
- The RefinedWeb Dataset for Falcon LLM（Penedo et al., 2023）——只靠网页数据也能练出强模型
- MiniCPM（2024）——WSD 调度
- 站内：[Transformer 架构](/llm-basics/transformer) · [分布式训练专题](./distributed-training/overview.md) · [微调与对齐专题](./fine-tuning/overview.md)
