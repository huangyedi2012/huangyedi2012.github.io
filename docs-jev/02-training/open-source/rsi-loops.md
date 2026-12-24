---
slug: /open-source/rsi-loops
sidebar_position: 5
title: 自我改进循环与研究自动化
description: RSI（recursive self-improvement）不是新算法，而是把候选训练、评测门控、权重平均打包成自动化循环的工程纪律——Karpo 靠它登上榜单第二，RSI-Jev 用它 75 天发了 10 版
keywords: [RSI, recursive self-improvement, 自我改进, Model Fusion, model soup, 研究自动化, AutoScientists, 评测门控, seed 噪声]
---

# 自我改进循环与研究自动化

2026 年的决策模型榜单上出现了一类新选手：它们不是"某团队训了一版"，而是**一条自动化循环跑出来的产物**——Karpo Decision 31B（[榜 =2](./rlcd/karpo-decision-31b.md)）由 RSI 循环加 Model Fusion 产出，[RSI-Jev](./rlcd/rsi-jev.md) 则把整个研究过程本身交给 agent，75 天发布了 10 个版本、记录了 912 个实验。

先说结论：**RSI（recursive self-improvement，递归自我改进）不是新算法**。它的组件——候选训练、评测门控、权重平均、策略梯度——全是成熟技术。新的东西是把它们打包成一条**带纪律的循环**，并且让这条循环尽可能少依赖人。

## 概念的源流

- **1965**：I.J. Good 提出"超智能机器"的最后一个发明将是更优秀的机器——"智能爆炸"的思想实验，RSI 最早的出处。
- **2010s–2020s**：主要作为 AI 安全讨论的概念（Bostrom、Yudkowsky 一脉），谈的是能力失控风险，离工程很远。
- **2024–2025，工程化前奏**：Self-Rewarding Language Models（Meta，2024）让模型给自己当评委；Darwin Gödel Machine（Sakana AI，2025）让 agent 改写自己的代码；AlphaEvolve（DeepMind，2025）用进化循环改进算法——"循环 + 评测门控 + 自动迭代"开始有了可复制的模板。
- **2026，Jev 生态落地**：Karpo 把 RSI 用作发布流程，RSI-Jev（AutoScientists 一脉）把 RSI 用作研究流程本身。

## 循环长什么样：以 Karpo 为例

每一轮四步：**训练候选 → 给每个候选打分 → 融合出一组权重 → 与现任比较，只在赢时替换**。

关键不在步骤本身，而在三条纪律：

1. **接受规则先于运行固定。** 不是跑完看结果再挑标准。
2. **双 seed 判平局。** 同一配方的两个随机 seed 在内部评测集上就差 1.4 点（72.05% vs 70.62%）——两个配方的差距落在这个噪声里，一律判平局、什么都不替换。Karpo 发布后的多轮尝试（继续训练、调整融合权重、换配方）没有任何一轮过线。
3. **只在赢时替换。** 评分用公开套件 : 自建未见域集 = 6:4 加权（与 Decision Index Full 的权重一致），未见过域集**只用于打分、从不参与训练**。

融合那一步就是 model soup：5 个 checkpoint（3 个全参微调 + 2 个 LoRA，LoRA 先折算进权重）做均匀平均。效果是公开分不变、未见域 +1.6 点——平均保留了早期 checkpoint 的泛化。TIES、DARE、逐层缩放、进化搜索都试过，没有明确超过均匀平均；进化搜索只在搜索用的几百道题上涨分，held-out 上不涨——**搜索本身过拟合了**。

## 自动化研究循环：以 RSI-Jev 为例

RSI-Jev 更进一步：连"提出下一步做什么"都是自动的。75 天里循环跑了 33 轮数据迭代，发布 10 个版本（v1.0 → v7.1-VL），**912 个实验全部记录，包括失败的**。每一版都在修上一版的具体问题：冻结塔训坏了通用知识就给底层降学习率；RL 首次有效靠的是 listwise rerank 奖励 + KL anchor；权重平均导致欠自信就重拟合温度；early-exit head 数值溢出就加 QK-norm（它与 softcap 是同一问题的两种解法，机制对照见 [Gemma 4 31B](/models/gemma-4-31b)）。

这条线的谱系是 AutoScientists（哈佛 MIMS 实验室）——"让 agent 自己做研究"的框架，RSI-Jev 是它的下一代实例。算力门槛不高：HP ZGX Nano（GB10 桌面工作站）级别。

## 为什么决策模型特别适合这种循环

循环的核心成本是"打分"。决策模型的打分恰好**又便宜又客观**：

- 输出是带校准概率的选项分布，**恰当评分规则给出客观分数**——不需要人判断"这个回答好不好"；
- 单次决策几百毫秒，一个评测套件几分钟跑完；
- 任务分布（题型、选项格式）相对稳定，评测集可复用。

对比 LLM 生成任务：同样的循环在开放式生成上会卡在"奖励从哪来"。所以 RSI 循环先在决策模型生态里跑通，不是偶然。

## 已知的问题与边界

- **评测过拟合是头号风险。** Karpo 自己公布的对照：一次训练里公开分从 73.15 涨到 75.09，内部未见域集却从 72.1% 跌到 69.8%。榜单因此把排名权重移到了私测（同技能 60% + 新领域 40%）。**只追公开分反而掉排名。**
- **循环的上限 = 评分器的质量。** 评分器看不见的偏差，循环会忠实地放大。Karpo 的对策是维护一套"发布后才补建"的盲测集；RSI-Jev 的对策是记录全部失败实验并给最弱 family 定向补数据。
- **RSI ≠ AGI，也不神秘。** 它是训练工程的方法论；去掉"递归自我改进"的科幻滤镜，本质是**评测门控的自动化消融搜索**。
- **与 RLCD 正交。** RLCD 训练单次决策的概率分布，RSI 在模型层面循环选优——Karpo 两个都用：RLCD 负责"每个候选怎么训"，RSI 负责"哪个候选上线"。

## 延伸阅读

- [Karpo Decision 31B](https://karpo.ai/blog/karpo-decision-31b)——RSI 循环、Model Fusion 与"决策模型容易过拟合"的完整叙述；本站[模型页](./rlcd/karpo-decision-31b.md)
- [RSI-Jev](https://github.com/Shanghua-Gao/RSI-Jev)——75 天研究循环的全部实验记录；本站[模型页](./rlcd/rsi-jev.md)
- [AutoScientists](https://github.com/mims-harvard/AutoScientists)——自动化研究框架（RSI-Jev 的上游）
- Wortsman et al., [Model soups](https://arxiv.org/abs/2203.05482)（2022）——权重平均的出处
- Yuan et al., [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020)（2024）；Sakana AI 的 Darwin Gödel Machine 与 DeepMind 的 AlphaEvolve（2025）——循环思想在 agent 时代的工程化前奏
- I.J. Good, *Speculations Concerning the First Ultraintelligent Machine*（1965）——"递归自我改进"的思想源头

- 上一篇：[Laya](./rlcd/laya.md)；回看：[RLCD 与强化学习综述](./rlcd/overview.md)、[开源复现综述](./overview.md)
