---
slug: /open-source/karpo-decision-31b
sidebar_position: 1
title: Karpo Decision 31B
description: RSI 多轮自我改进 + Model Fusion + RLCD：Karpo 31B 的完整训练配方，Decision Index 发布时自报第 1（Full 73.9），0.4.1 榜单 =2（Full 73.86），Top-1 ECE 0.023
keywords: [Karpo Decision 31B, RSI, recursive self-improvement, Model Fusion, model soup, RLCD, Gemma 4, 决策模型训练]
---

# Karpo Decision 31B

> **开发方 · Karpo Research**：MachinePulse 旗下的 agent 决策模型团队（新加坡注册的 MachinePulse PTE.LTD），运营 karpo.ai 平台对外提供 Karpo Decision 托管 API；开源权重发布在 Hugging Face 的 MachinePulseAI 组织下，推理代码在 machinepulse-ai 的 GitHub 上。

Karpo Research（MachinePulse）于 2026-11-13 发布的多模态决策模型，基座 **Gemma 4 31B**，另有 0.8B–12B 共 5 个尺寸开源，全家族共 6 个尺寸。是训练细节公开得最丰富的社区方案之一。

| 项目 | 内容 |
| --- | --- |
| 基座 | Gemma 4 31B |
| 方法 | RSI 多轮循环 + Model Fusion + RLCD |
| 校准 | RLCD + 按题型温度（held-out 拟合） |
| 结果 | 发布时自报 Decision Index Full **73.9**（300 模型第 1）；0.4.1 榜单 Full **73.86（=2）**；Top-1 ECE **0.023**；JevBench Calibration 94.1 |
| 榜单 | Decision Index 0.4.1 **=2**（与 GLiDE、kudhab 并列）· Full 73.86 / Public 75.05 |

## 模型设计

Karpo 的整体形态与 Jev 的"共享 state + 隔离问题分支 + 直接读概率"一脉相承，但把每个环节都讲到了实现层。一张图看懂它如何读出一个问题的答案：

![Karpo Decision 31B 的读出头设计：一个问题 = 问题文本 + 带选项码的选项 + 读出标记；读出头对 255 个选项码打分并归一化成本题概率](/img/karpo-readout-head.svg)

*图：读出头如何把读出标记处的隐状态 $h$ 变成每个选项的概率（源自 Karpo 原文）*

### 读出头：直接读出选项概率

- 每个问题的选项用 **option codes**（A、B、…、Z、AA、AB、…）标注，整套码共 **255 个**。每个码都从 tokenizer 里挑选，并逐一验证：无论出现在 "Answer: (" 之后还是换行加 "(" 之后，都切分为**同一个单 token**——模型看到的标签与它读出时用的 token，永远不会错位。
- 选项之后是**读出标记**（readout marker，如 `Answer: (`）——在标记处读出隐状态 $h$，之后**不生成任何东西**，模型从不"写"答案。
- 推理代码（`codes.py`）把这层验证落成逐码执行：候选码按 A–Z、再 AA–ZZ 的顺序尝试，每个码要连过三关——自身是单 token、不与先前的码共用同一个 token、拼进 chat 模板后仍是同一个单 token（用探测句 "Choose an option." 接 assistant 开头验证；与上一条原文说的两个位置一样，验的都是"标签进上下文后不裂分"这一件事）；凑不满 255 个合格码就直接报错。

拿到 $h$ 后，读出头给每个选项码打一个分，再把**本题自己的选项**归一化成概率：

$$
z = Wh, \qquad p(k) = \frac{\exp(z_k / T)}{\sum_{j \in \text{本题选项}} \exp(z_j / T)}
$$

softmax 只在当前问题自己的选项上做；$T$ 是**按题型拟合的温度**。$W$ 的每一行**从基座 LM head 里该选项码 token 的那一行初始化**——模型从第 0 步就"认识"这些标签（Geuter 等人的开源配方也这么做）。读出头恒为 **float32**——官方 FP8 / NVFP4 量化只动 decoder 投影，读出头、视觉塔、embedding 与 norm 都不在量化范围。

输出端的 **logit softcap**（Gemma 系输出 logits 前的最后一变：$z \mapsto 30\tanh(z/30)$，机制与取舍详见 [Gemma 4 31B 篇](/models/gemma-4-31b)）在这里有一个决策模型最在意的后果：**置信度封顶**。softmax 之后概率永远到不了数学上严格的 0 或 1——再自信也不会给出"100.0%"，极端过自信被压住，永远给"不确定"和翻盘留一条缝。

kudhab 的 readout 同样保留 $30\tanh(x/30)$ 的 softcap（见[蒸馏一章](../distilled/kudhab.md)）——这是 Gemma 系方案的通行做法。

### 多问题一次前向：先列问题，再读 state

一次请求 = 一个 state + 任意多问题，编码成**一条序列**：先列出全部问题，然后是 state，之后是每个问题的选项和读出标记。这一"问题清单前置"的排布学自 [FlexDM](../calibrated/flexdm.md) 与 jev-brain（原文致谢写明）。

- **页面只读一次**：浏览器 agent 里一个页面常常超过 10k token，而一个问题只有几十个 token——分开问就要反复读页；
- **先看问题清单再读 state**：模型带着"要问什么"去读证据；
- **不静默截断**：超过 32k 的请求按段切分（每段带完整共享内容和问题清单）；单个问题装不下时直接显式报错。

### Branch attention：共享计算、独立作答

![Branch attention 示意图：一条序列 = 共享块（system turn + 问题清单 + state）+ 每个问题一个分支；左侧是 10 个 global 层的注意力矩阵，右侧是 50 个 sliding-window 层的注意力矩阵](/img/karpo-branch-attention.svg)

*图：Branch attention 的注意力矩阵——行是"谁在读"，列是"被谁读"，有色格子 = 该行 token 能读该列 token（源自 Karpo 原文）*

**怎么读这张图：**

- **顶部序列条**：一次请求就是一条序列——**共享块**（system turn + 问题清单 + 常常 10k+ token 的页面 state），之后每个问题一个**分支**（问题 + 选项 + 读出标记）。两条箭头标出 **position ids 在共享块末尾重启**：每个分支从 0 重新数位置，所以每个问题看到的 state，与它单独被问时完全一样。
- **左图，10 个 global attention 层**：共享块内部的 token 互相可读（双向），但**永远读不到任何分支**；分支能读共享块 + 自己（双向），**读不到别的分支**——深蓝格子是分支 1 读自己，橙红格子是分支 2 读自己，跨分支的区域全是空白。
- **右图，50 个 sliding-window 层**：同一个矩阵，但只允许窗口内读取（真实窗口 1,024 token，图里画成 4）——共享块只读窗口内**更早**的 token（因果）；分支读共享块的**最后 1,023 个 token** 加上自己之前的 token。
- **图底结论**：页面无论多少问题都只读一次；没有任何问题能看到另一个问题的选项。

:::note[致敬链]
原文致谢还写明："共享块 + 分支 + 双向 global 层"的规则学自 **Sieve-31B-v3**（question-list-first 的出处见上文）。社区方案是站在彼此肩膀上的——这也正是[蒸馏链与权重平均](../../overview.md)之外，另一条清晰的传承线。
:::

## 损失设计：RLCD

读出头输出的是概率，概率要训得可信才有用：模型不但要选得对，还要说得准——置信度与自身正确率相称，agent 才敢在阈值之上自动执行、在阈值之下转交人。Karpo 的每个候选模型都用 **RLCD**（Reinforcement Learning for Calibrated Decisions，为校准而强化学习）训练。

RLCD 这个名字不是 Karpo 起的：它源自 TypeSafe 的发布文章——官方只定义了"为校准而优化"这个训练任务（与 RLHF、RLVR 并列的后训练路径），并没有公开具体算法；Karpo 做的是把它落成一套具体配方，也就是下文 RSI 循环第 ① 步"训练候选"所用的配方。官方说了什么、没说什么，见[训练原理](../../training-pipeline.md)。

### 原文说了什么：一段话，四条

原文关于损失设计的表述只有「Calibration」一节里的一段话，逐句翻译如下：

- **奖励**——「*the reward is a strictly proper scoring rule on the model's full probability distribution, so the highest reward comes only from reporting true confidence*」：奖励是对模型**完整概率分布**打分的严格恰当评分规则，只有报告真实置信度才能拿最高分。
- **软目标**——「*Where labels disagree, the target keeps the distribution rather than collapsing it to one answer*」：标签有分歧时，目标保留整个分布，不塌缩成单一答案。
- **外加的校准损失**——「*A right-or-wrong reward is not enough: … reinforcement learning with such a reward raises accuracy but leaves them extremely overconfident; an added loss on the decision probability itself removes that extreme overconfidence*」（引文 [13]，Yaldiz et al. 2026，arXiv:2601.13284）：对/错奖励不够用——会提升准确率，但留下极端过自信；在决策概率本身再加一项损失，即可消除。
- **按题型温度**——「*After training, each question type gets its own temperature, fitted on a held-out set*」：训练后每个题型在 held-out 集上各拟合一个温度。

RLCD 这个词的出处，原文自己也在参考文献里标了（引文 [12]）：TypeSafe 2026 年 9 月的发布文章「Introducing System One Models & Jev」，并注明 "(origin of the term RLCD)"。

### 原文没说的：四件事都不明确

- **用的是哪个评分规则**。只给了"严格恰当"这条性质——log loss、Brier 还是别的，未指明；
- **"强化学习"用的是什么算法**。策略梯度的具体形式（REINFORCE / PPO / GRPO）原文未提；
- **外加校准损失的形式与权重**。只说"加一项损失"，加的是什么、与主奖励怎么加权，未提；
- **软目标怎么聚合**。"保留分布"是取标注比例还是别的构造方式，未提。

### 选项顺序：打乱进训练，排列平均留给部署

训练数据端还要处理决策模型的一个经典毛病：**选项标签偏好**——LLM 答选择题时偏爱特定标签（Zheng et al. 2024）。凡是顺序不承载含义的选择题，Karpo 在训练时随机打乱选项并对同一题训练多次。这个"顺序不承载含义"的判定在推理代码里是一套正则启发式（`train/order.py`）：指向其他选项的（all of the above、both A and C、(B)）、顺序承载含义的（连续整数评分档、量表词选项）、题干按位置点名的（the second option）或把选项写进题干的，一律不动。

打乱只做在训练端；要不要在推理端再补偿，留给部署者按延迟预算决定。Decision Index 引擎提供三种读法——**joint**（默认，整条序列一次前向）、**single**（逐题单问，正好可对照 Branch attention "与单独被问一致"的承诺）、**reversed**（正序、倒序各读一次，逐选项平均概率）。不过 Karpo 自己的实测把排列平均挡在了发布版之外：早期 checkpoint 上公开分 +0.07–0.16、未见域没有变化，中位延迟却从 94 ms 涨到 162 ms——发布版只读一次。

### 校准的边界：基率漂移

校准只在它被测量的基率（base rate）上成立：部署时基率漂移，置信度会跟着漂移，固定阈值就不再意味着同样的事。发布版**未做基率校正**；一个免标注的可选项是 EM prior correction——用模型在参考数据上的平均预测充当先验做校正，Karpo 尚未在其上测量。

### 成绩

这套设计的成绩：JevBench 公开题目上 Top-1 ECE **0.023**（置信-准确平均差 2.3 个百分点）；JevBench 校准轴得分 **94.1**，在 261 个排名模型中排第 2。

## 工程实现：训练与推理

损失定了概率怎么训得可信；这一章是让模型真正跑起来的另一半工作——训练侧的 kernel 与梯度精确性，推理侧的延迟与显存。

### 训练侧

Branch attention 的工程量大头在训练时，五个要点：

- **先计划、后执行。** 每个打包批次只做一次"规划"：列出每个分支的 query、它允许读取的共享块 K/V、以及它自己的 K/V——60 层与激活重算全部复用这一份计划，不再逐层重新决定谁读谁。
- **梯度精确回传。** 分支读取共享块的 K/V 时，反向传播把每个分支的梯度**精确累加**回共享块，没有任何近似——训练与推理跑的是同一个可微前向。
- **sliding-window 层：FlashAttention 4 的 varlen kernel。** 整个批次一次调用，query/key 边界各自独立；每个分支能看到共享块的**最后 1,023 个 token**。30k-token 分支布局上，前向 + 反向从 14.7ms 降到 **8.5ms**。
- **global 层：cuDNN 新 attention kernel。** Gemma 4 的 global 层 head dim 是 512，超出 FlashAttention 支持的 256；改用 cuDNN 的新 kernel，按长度分桶预编译、前向 padding 以保证梯度精确。16k-token 批次上，前向 + 反向比 memory-efficient attention 快约 **4×**。
- **数值对齐。** 输出与梯度对齐参考实现，误差只在 bf16 舍入范围内。

### 推理侧（Serving）

- **一次前向、零解码。** 所有问题的概率出自一次前向，输出 token 为 0；最后一个 global attention 层只在各读出标记处运行，不跑整条序列。
- **共享 KV 跨问题复用。** 共享块的 K/V 每个请求只算一次，每个分支只追加自己的部分——问题越多，单题越便宜：1k–4k token 的请求里，1 个问题中位 371ms，16–63 个问题合计 653ms（约合每题 10–41ms）。
- **变长打包，无 padding。** 序列首尾相接打进一次前向（varlen attention，互相不可见）；60 层里 50 层只看最后 1,024 token，所以长请求的注意力成本与 KV 显存大头来自那 10 个 global 层。
- **FP8 + CUDA graphs。** 线性投影跑 FP8；单问题请求回放启动时捕获的 CUDA graphs，去掉逐 kernel 启动开销。峰值显存 80GB → 约 60GB；全量公开套件 75.0 分与 bf16 相同。
- **自写 Triton global attention。** RTX PRO 6000（sm_120）上没有支持 head dim 512 的现成 kernel，global 层一度占 32k-token 请求的一半 GPU 时间；自写 flash-attention 前向后提速 1.8–2×，32k 请求从 10.4s 降到 8.0s，答案只有 bf16 噪声级差异（99.8% 相同首选）。

三条 serving 路径在 2,000 请求分层样本（单张 RTX PRO 6000、逐请求）上的实测：

| 路径 | 中位 | 均值 | p80 | p95 | 吞吐 |
| --- | --- | --- | --- | --- | --- |
| bf16 | 94 ms | 278 ms | 239 ms | 603 ms | 4,577 tok/s |
| FP8 + CUDA graphs | 74 ms | 201 ms | 152 ms | 382 ms | 6,344 tok/s |
| + Triton global attention | **73 ms** | **179 ms** | **148 ms** | **362 ms** | **7,100 tok/s** |

超过 8k token 的请求收益最大：均值延迟从 bf16 的 6.1s 降到 3.6s。

## 训练方法：RSI 循环

架构与损失都定了，再看模型怎么被造出来。**RSI（recursive self-improvement）** 是团队给这套循环起的名字：一轮接一轮地跑，每个决策都尽量在模型没见过的问题上做。

![RSI 循环图：① 训练候选 → ② 打分 → ③ 融合 → ④ 与当前模型比较；只有领先才替换](/img/karpo-rsi-loop.svg)

*图：一轮 RSI——训练候选、逐一打分、融合出候选、与当前模型比较（源自 Karpo 原文）*

**怎么读这张图：**

- **四个步骤**：
    - **① 训练候选**：每个候选都用上文的 RLCD 配方训练，full fine-tuning 与 LoRA 两种 regime、多个训练长度各出若干候选；
    - **② 打分**：在 public suite 与 unseen domains 上给每个候选打分——unseen-domain 评测集（10 categories、283 subcategories）**只用于打分、不用于训练**，防止过拟合到评测；
    - **③ 融合**：把入选的 checkpoint 融合成一组权重（fused candidate）——本轮是 5 个 checkpoint 的 uniform average（model soup）：3 个来自全参微调、2 个来自 LoRA（LoRA 权重先 fold 再平均），融合后不再继续训练；
    - **④ 与当前模型比较**：同技能结果（public suite）占 **60%**、新领域结果（unseen domains）占 **40%**，与 Decision Index Full 分的口径一致；
- **第 4 步的两种结果**：领先（Ahead）才升级，且下一轮必须打败它；没领先（Not ahead）就维持现状，fused candidate 直接丢弃；
- **图底结论**："新模型只有在打败当前模型时才被替换"。Karpo Decision 31B 是第一个这样升级出来的模型；发布后的每一轮都没有再打败过它。

纪律细节：接受规则先于运行固定；每臂 2 个随机 seed，差异落在 seed 噪声内视为平局（同 recipe 不同 seed 差 1.4 点：72.05% vs 70.62%）。

**训练数据的来源：原文未说明。** 每轮候选的训练数据从哪来、轮与轮之间是否更换，原文与 HF 模型卡都没有交代；能确认的只有评测侧的隔离——unseen-domain 评测集只用于打分、不入训练。

### Model Fusion：五个 checkpoint 平均成一个

RSI 第 ③ 步的融合，学术名叫 **model soup**：把 5 个 checkpoint 的权重**逐个参数取平均**，得到一个候选。本轮的 5 个里，3 个来自全参微调 run、2 个来自独立的 LoRA run——LoRA 训练的是小矩阵（低秩）更新，平均前先把这些更新折入（fold）主干权重。

**为什么平均有效？**

- **早期 checkpoint 泛化更好，后期更特化。** 跨训练阶段平均，等于同时保留两者的长处——原文的数据：公开分持平于最终 checkpoint（75.07 对 75.09），unseen-domain 准确率却是早期 checkpoint 的水平（**72.3% 对 70.7%，+1.6 点**）；
- **LoRA 负责"多样性"。** LoRA 学得少、忘得也少；来自独立 run 的 checkpoint 彼此差异大于同一 run 内前后 checkpoint，而差异大恰恰有利于权重平均；
- **融合出来的仍是普通模型**——架构、参数量、推理成本都和单个 checkpoint 一样。

| 模型 | DI public（37 benchmarks） | 内部评测集 | 推理成本 |
| --- | --- | --- | --- |
| 最佳单 checkpoint | 75.09 | 70.7% | 1× |
| **Model Fusion**（5 个平均，发布版） | 75.07 | **72.3%** | 1× |

公开分上，融合版与最终 checkpoint 持平、比进入平均的另外四个高 **0.8–2.5 点**；在比较过的 7 个候选里，没有任何一个在知识准确率或安全性上超过融合版。

**试过但没用的：** TIES、DARE、按层缩放微调更新都没有明确胜过 uniform average；对逐层组合并系数做进化搜索，只在搜索用的那几百题上涨分、held-out 上不涨——搜索本身过拟合了。调整融合权重的六种组合（换权重/换成员/加成员）收益全部落在 seed 噪声内（unseen 72.4–72.7% 对 72.3%），视为平局，保留 uniform average。**融合之后继续训练，每次都更差**——发布后不再训练。

RSI 的谱系（从 I.J. Good 的思想实验到 agent 跑研究）、为什么决策模型特别适合这种循环、以及它的已知边界，见开源复现实践末尾的[自我改进循环与研究自动化](../rsi-loops.md)。

## 结果

架构、训练、校准都过一遍之后，汇总它的关键数字（截至发布时点的自报口径，榜单名次见上方速览表）：

- Decision Index 0.3 public（37 benchmarks）**75.0**（官方 kit）；
- JevBench Capability **87.2**（243 个 Jev-class 开源模型第 3）；四轴 Intelligence 80.2 / **Calibration 94.1** / Speed 88.3 / Cost 57.9；
- Top-1 ECE **0.023**；中位延迟 95 ms / p80 245 ms（RTX PRO 6000，全部 140,217 请求）；
- unseen-domain 全集均值 65.5%（Jev 1.14 为 60.8%），10 类全部领先；fusion 相对最佳单 checkpoint 在 unseen 上 **+1.6 点**。

## 原文

- [Karpo Decision 31B](https://karpo.ai/blog/karpo-decision-31b)
- 权重：[MachinePulseAI/karpo-decision-31B](https://huggingface.co/MachinePulseAI/karpo-decision-31B)（发布时 MachinePulse Community License，2026-11-16 起转 **Apache-2.0**）；代码 [machinepulse-ai/karpo-decision](https://github.com/machinepulse-ai/karpo-decision)
