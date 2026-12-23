---
slug: /open-source/flexdm
sidebar_position: 1
title: FlexDM 与 FlexDM-LoRA
description: "KAIST FlexML Lab 的 FlexDM 与 FlexDM-LoRA：Gemma 4 31B 上不改权重的 question-first 读法与 ≤3,000 token 两遍读取、Answer: ( 处的选项标签读出与温度校准；LoRA 只训 7 个投影的低秩旁路，自蒸馏损失 CE + KL + Brier，双 seed 拼接成 rank-128"
keywords: [FlexDM, FlexDM-LoRA, LoRA, 自蒸馏, Brier, 温度缩放, question-first, 两遍读取, Gemma 4 31B, 推理优化]
---

# FlexDM 与 FlexDM-LoRA

> **开发方 · Hyunjae Cheon（천현재）**：KAIST 电气电子工程系 FlexML Lab 的硕士生，FlexDM 是其个人研究项目而非公司出品——也因此把失败实验与调参事故写得格外坦诚。

KAIST 的 Hyunjae Cheon（FlexML Lab）的两个方案：**FlexDM**（纯推理方法，不改权重）与 **FlexDM-LoRA**（v1.0 / 2.0 / 2.1，基座 gemma-4-31B-it 上的轻量适配器 adapter）。代码 MIT、adapter CC BY-SA 4.0。两者共用同一套读法：**不生成文本，在 `Answer: (` 位置读出选项标签的概率**；FlexDM 把这套读法用于冻结基座，FlexDM-LoRA 则把同一套读法作为训练目标，在冻结基座上挂 LoRA。

> **阅读前说明**：本文的分数来自社区榜单 **Jev Decision Index**。**Full** 是含私测的完整分（same-skill 同技能 60% + new-domain 新领域 40%），**Public / 公开指数**只算公开基准，两者与各面板版本（如 0.3 / 0.4.1）不能直接混比；**公开样本**指原文用公开基准做的 2,000 请求对比实验。题型上，`choice` 是多选项题，`noul` 是是 / 否题，定义见 [Jev 原语](/jev/usage/primitives)。榜单全景与排名口径见[开源复现实践总览](/jev/open-source/overview)。

| 项目 | 内容 |
| --- | --- |
| 基座 | google/gemma-4-31B-it（60 层 decoder：10 层 global + 50 层 sliding-window，全部因果） |
| 方法 | FlexDM：推理排布与读出优化，不改权重；FlexDM-LoRA：冻结基座 + 7 个线性投影上的低秩旁路，自蒸馏 |
| 读出 | `Answer: (` 末位隐状态 → tied 输出层取选项标签 logits → softcap 30 → 按选项数温度 $T$ 做 softmax |
| 训练 | CE + 1.0 · KL（教师 = 冻结基座自己）+ 0.3 · Brier；LoRA rank 64（v2.1 拼接为 128）、7 个投影、dropout 0、lr 1e-4、1 epoch |
| 校准 | 事后按题型拟合 $T = 10.9757 - 1.7016 \ln n$（choice，$n$ 为选项数）；noul 为 $T = 10.732$ |
| 数据 | v1.0 90,007 → v2.0 115,249 → v2.1 180,101 题（与公开测试集严格去重） |
| 结果 | FlexDM Full **67.56**；FlexDM-LoRA v2.1 Full **71.61**（same-skill 66.36 / new-domain 62.57，new-domain 全场第 2） |
| 榜单 | FlexDM-LoRA v2.1 **=3** · Full 71.61 / Public 68.99；FlexDM 纯推理 =7 · Full 67.56 |

## 模型架构

### 基座：Gemma 4 31B 的 60 层 decoder

两个方案都从 `google/gemma-4-31B-it` 出发，**不加新读出层、不生成文本、不修改注意力规则**。基座的关键配置如下（完整说明与部署注意见 [Gemma 4 31B 架构](/models/gemma-4-31b)）：

| 项目 | 配置 |
| --- | --- |
| 层数与类型 | 60 层 decoder：50 层 sliding-window + 10 层 global（第 5、11、…、59 层，每 6 层 1 个） |
| 隐藏维度 | hidden 5,376；MLP 21,504（GELU tanh）；RMSNorm $\varepsilon=10^{-6}$ |
| 注意力头 | 32 个 Q head；sliding 层 head_dim 256 / 16 个 KV head；global 层 head_dim 512 / 4 个 KV head |
| RoPE | sliding 层 $\theta=10^4$；global 层 $\theta=10^6$、partial rotary 0.25（proportional） |
| 窗口 | sliding 层窗口 1,024 token；60 层全部保持因果掩码 |
| 输出端 | 词表 262,144，embedding 与输出层 tied；final logit softcap 30 |
| global 层 K/V | `attention_k_eq_v = true`：V 复用 $k_{\text{proj}}$ 的输出，没有独立 $v_{\text{proj}}$ |
| 服务上限 | FlexDM 的 vLLM 配置最大 131,072 token；超长请求直接拒绝、绝不截断 |

两个方案的区别只在权重：**FlexDM 完全冻结基座**，只改 prompt 排布与读出；**FlexDM-LoRA 也冻结基座**，但给 60 层里的线性投影各加一条低秩旁路（$\Delta W$），并用自蒸馏损失训练这些旁路。读出方式、`Answer: (` 位置、softcap 和温度公式两边完全一致。

### FlexDM：只改读法，不改权重

FlexDM 不训练任何参数，全部工作发生在一次前向的**输入排布**与**读出位置**上。整体架构如下图：

![FlexDM 推理架构：问题清单前置排布、≤3,000 token 两遍读取、60 层因果 Gemma 4 31B decoder、Answer: ( 处经 tied 输出层取选项标签 logits 再经 softcap 与温度 softmax 得到选项概率，服务侧用 vLLM FP8 与 prefix cache](/img/flexdm-architecture.svg)

提示词按以下形式组织（问题清单前置 + 正文 + 本题与选项，最后停在 `Answer: (`）：

```text
Questions that will be asked about the context:
- Q1
- Q2

Context:
<state>

Question: Q1
Options:
(A) ...
(B) ...
(C) ...
Answer: (
```

- **问题清单前置（question-first）**：通常做法是先给正文再给问题，模型不知道要找什么就先读完了正文；FlexDM 把本次请求的问题列表提到正文前。公开样本 2,000 请求上，仅这一改动就把样本指数从 **55.45 提到 61.03（+5.6）**。
- **≤3,000 token 时整段读两遍**：在提示词里加一句 `Read the same input again before answering:`，然后把原输入（问题清单 + 正文 + 本题与选项）再完整写一遍，第二份同样以 `Answer: (` 结尾。由于 decoder 因果注意力只能看前面的 token，第二份里的每个 token 都能看到第一份的全部 token，**等效于让正文被双向重读**。公开样本上再 **+1.79**，完整 FlexDM 到 **62.82**；选项顺序反转后 top-1 变化率从 9.19% 降到 7.21%。
- **长度阈值来自 prefix cache 的代价**：一开始对所有请求读两遍，3 小时只完成 2,000 请求中的 402 个，一条长检索请求耗时 1,446 秒、比读一遍慢 28 倍——因为第一份副本结尾随题目选项变化，第二份副本无法复用第一份的 cache，题目数多时会把正文重算很多次。把上限收紧到 3,000 token 后兼顾收益与延迟；放宽到 6,000 token 分数几乎不变（62.92）却更慢。

不同 Prompt 组合与两遍读取长度阈值的对比如下（vLLM FP8，公开样本 2,000 请求；延迟为原文按套件权重折算的中位数 / 均值 / p80）：

| 读法组合 | 样本指数 | 相对基准 | 延迟中位数 / 均值 / p80 (ms) |
| --- | --- | --- | --- |
| 正文先（基准） | 55.45 | — | 73 / 190 / 240 |
| 问题先，读一遍 | 61.03 | **+5.58** | 77 / 235 / 261 |
| 问题先 + ≤3,000 token 读两遍（FlexDM） | **62.82** | +7.37（比问题先再 +1.79） | 145 / 412 / 621 |
| 问题先 + ≤6,000 token 读两遍 | 62.92 | +7.47（比 FlexDM 仅 +0.10） | 154 / 499 / 685 |

原文把问题先行的增益记为 +5.6、两遍读取的增益记为 +1.79；阈值从 3,000 放宽到 6,000 token 只多 0.10 分、延迟却更高，所以最终停在 3,000。表中延迟是原文按公开套件权重折算的值，与后文榜单官方设备的中位数口径不同。

**读出位置**：在 `Answer: (` 处取末位隐状态 $h$，经模型自己的输出层（与 token embedding tied 的 262,144 词表矩阵）得到词表 logits，**只取本题 $K$ 个选项标签**（$A$、$B$、…）对应的 logits $z_{\ell_k}$，先过基座保留的 final logit softcap 30，再按分类温度 $T$ 做 $\mathrm{softmax}$：

$$
\tilde z_{\ell_k} = 30\tanh\!\left(\frac{z_{\ell_k}}{30}\right), \qquad
p_\theta(k) = \frac{\exp(\tilde z_{\ell_k}/T)}{\sum_{j=1}^{K}\exp(\tilde z_{\ell_j}/T)}
$$

其中 $K$ 是本题选项数，概率只在本题 $K$ 个标签上归一、不对全词表做 $\mathrm{softmax}$。`noul`（是/否）题走同一套读出，只是固定 $T = 10.732$；`choice` 题的温度随选项数 $n$ 变化，见下文[校准](#校准按题型重拟合温度)。温度只缩放分布、不改变 $\mathrm{argmax}$，所以不影响准确率。

#### 服务实现与无效尝试

- **vLLM 0.30**：加载时做 FP8（block 量化），一请求内多个问题共享正文到该位置的 prefix cache；最大 131,072 token。vLLM 返回的是 **softcap 之后的 logprob**，与 transformers 引擎（softcap 前）数值不同——按「是」的概率排序的检索题曾因此高出 3~4.5 分，后来 LoRA 训练损失也固定用这个读出值。
- **数值一致性**：FP8 与 bf16 的 top-1 一致率 98.98%；官方复现一致率 100.00%（831 行）；公开套件 140,178 行无错误跑完。官方设备上延迟中位数 108.6 ms / 均值 300.9 ms / p95 1,106 ms（研究室的限功耗 Max-Q GPU 上为 146 / 403 / 534 ms）。
- **试过但没用**：低置信度逆序重读（−0.57 ~ −0.38，且只在扫过 5% 比例的同一批样本上才有效）、全题两序平均（−0.58）、选项循环移位（−0.62 ~ −0.25）、短请求读三遍（−0.95）、用只读问题的概率消选项偏置（−0.90 ~ −0.13）、在问题之间共享第二份副本（−0.88）。重跑发现仅改变一次处理 token 数就能让样本指数波动约 0.5，因此 0.5 以内视为噪声。
- **外部复现**：代码以 MIT 公开后，另一支 LoRA 团队 KnowLine 直接在原权重上套用了 FlexDM 的两遍读取，Qwen 35B-A3B 的 new-domain **+6.16**、Gemma 26B-A4B **+5.28**、4B **+3.26**；35B 的 Full 从 61.20 升到 65.77，榜位 37→21。

### FlexDM-LoRA：冻结基座 + 7 个投影上的低秩旁路

FlexDM-LoRA 的模型结构就是「冻结的 Gemma 4 31B + 每层线性投影上的 LoRA」。**LoRA 不新增读出层，也不改输入排布**；它只是把 FlexDM 的读法写进训练目标里。整体架构如下图：

![FlexDM-LoRA 架构：单个线性投影上冻结 W 与可训练低秩旁路 A、B 并联得到 y = Wx + sBAx；v2.1 把两个 seed 的 rank-64 LoRA 拼接成 rank-128，精确等于两增量平均；推理输入与读出和 FlexDM 相同，低置信度题倒序复读，vLLM 需把 k_proj LoRA 复制到 v_proj](/img/flexdm-lora-architecture.svg)

- **注入点**：60 层 decoder 的 7 个线性投影 $q_{\text{proj}}$、$k_{\text{proj}}$、$v_{\text{proj}}$、$o_{\text{proj}}$、$\text{gate}_{\text{proj}}$、$\text{up}_{\text{proj}}$、$\text{down}_{\text{proj}}$ 全部挂 LoRA；基座权重、RMSNorm、embedding 与输出层全部冻结。rank 64、dropout 0、lr 1e-4、1 epoch。
- **低秩旁路**：对每个投影，$y = Wx + s\cdot BAx = (W + s\Delta W)x$，其中 $\Delta W = BA$，$A\in\mathbb{R}^{r\times d}$、$B\in\mathbb{R}^{d\times r}$。这里的 $s$ 是**训练完成之后、服务时**套在已学增量外面的缩放系数，不是训练超参数：训练时 LoRA 前向使用完整的 $\Delta W$（等价于 $s=1$），$s$ 不参与梯度更新；服务时按预设规则选择 $s$——$s=0$ 等于退回冻结基座，$s=1$ 等于使用完整更新，$s=0.5$ 表示只用一半增量。v1.0 / v2.0 用 rank 64、$s=0.5$；v2.1 用 rank 128、$s=0.7$。各版本的数据规模与完整配置见下文[数据版本与训练配置](#数据版本与训练配置)。
- **强度不是越大越好**：10K 题试训 adapter 在 $s=1$ 时公开样本 +0.42；9 万题全量训练约 31 小时得到的 adapter 在 $s=1$ 时反而 **−0.66**（POP909 48.3→22.5、钓鱼判定 94.9→74.4、设备控制 80.0→62.5）；同一个 adapter 降到 $s=0.5$ 后变 **+1.29**，知识推理五任务平均 +3.58。这说明全量微调式的 LoRA 更新里混着有害方向，缩放整个 $\Delta W$ 能保留收益、压住破坏。
- **v2.1 的双 seed 拼接**：v2.1 用相同数据与配置训练两个 seed，各得 rank 64 的 $\Delta W_k = B_kA_k$。把两个 LoRA 分别放在左右两块，就得到**精确等于两次增量平均**的 rank 128 LoRA：

$$
\tfrac{1}{2}B_0A_0 + \tfrac{1}{2}B_1A_1
= \begin{bmatrix}\tfrac{1}{2}B_0 & \tfrac{1}{2}B_1\end{bmatrix}
  \begin{bmatrix}A_0 \\[2pt] A_1\end{bmatrix}
$$

  这里 $B$ 的行数（高度）乘 $\tfrac{1}{2}$ 表示对两个增量取平均；拼接后的 $W' = W + s\Delta W_{\text{rank128}}$ 与把两个 rank-64 adapter 各自以 $s/2$ 加回去等价，而且不合并也能直接上传到 vLLM 由服务端加载。因此 v2.1 服务时取 $s=0.7$，相当于两个 seed 的原始增量各按 $0.7/2=0.35$ 的强度生效。

  **注意 v2.1 不是直接训练了一个 rank-128 adapter**：训练时始终是两个独立的 rank-64 adapter（seed 0 / 1），拼接只发生在训练完成之后，版本表里的「服务 rank 128」是部署时的等效打包形式。直接训练 rank-128 与分别训练两个 rank-64 再拼接并不等价——前者走单条优化轨迹，后者是对两次独立训练的结果做精确权重平均，再表示成一个 rank-128 的等效 adapter。
- **vLLM 的 $v_{\text{proj}}$ 坑**：Gemma 4 的 10 个 global 层没有独立 $v_{\text{proj}}$，V 直接复用 $k_{\text{proj}}$ 的输出。transformers 里给 $k_{\text{proj}}$ 挂的 LoRA 会同时改变 K 和 V，但 vLLM 会单独走 $v_{\text{proj}}$ 的 LoRA；因此**服务用的副本必须把 global 层 $k_{\text{proj}}$ 的 LoRA 复制一份到 $v_{\text{proj}}$**。漏掉这一步不会有任何报错，只会让训练过的一部分变化静默消失。

## 训练与推理

读完结构，下面按 **怎么训（自蒸馏）→ 怎么校准 → 怎么服务** 的顺序看 FlexDM-LoRA 的完整流程。

### 自蒸馏：冻结基座自己当教师

训练整体结构如下图（训练输入、学生、教师与损失的关系）：

![FlexDM-LoRA 训练结构：训练输入与服务一致；学生是挂 LoRA 的冻结基座，教师是同一份冻结基座，大多数题用 FlexDM 正序与倒序分布平均，计算推理题用 thinking 模式答案分布，金标给硬标签；损失为 CE + 1.0 KL + 0.3 Brier，训练后按选项数拟合温度，确认集 ECE 从 0.123 降到 0.030](/img/flexdm-training.svg)

FlexDM-LoRA 的训练不引入第二个模型，教师就是**同一份冻结基座**。训练输入与服务时完全一致：question-first 排布、≤3,000 token 读两遍、一请求多个问题一起读，唯一新增的是**每个问题的选项顺序独立打乱**（防止模型记选项位置）。损失直接加在服务时读取的选项概率 $p_\theta$ 上（原文注明使用与服务时相同的温度）：

$$
\mathcal{L} = \mathrm{CE}(y, p_\theta) + 1.0 \cdot D_{\mathrm{KL}}(p_{\text{teacher}} \,\|\, p_\theta) + 0.3 \cdot \mathrm{Brier}(y, p_\theta)
$$

- $\mathrm{CE}(y,p_\theta)$：硬标签交叉熵，把正确选项的概率推高；
- $D_{\mathrm{KL}}(p_{\text{teacher}} \,\|\, p_\theta)$：软目标，学生分布对齐冻结教师；教师信号按题型二选一：
  - **大多数题**：基座按 FlexDM 排布读正序和倒序，两份**选项概率分布的逐项平均**——把基座已有的校准与知识留在学生里；
  - **计算 / 推理题（v2.0 起）**：基座在 **thinking 模式**（先输出思考过程、再给答案）下作答得到的答案分布——服务时学生不思考，相当于把思考的收益蒸馏进单次前向；
- $\mathrm{Brier}(y,p_\theta)$：多分类 Brier 项（选项概率向量与正确选项 one-hot 的平方误差），0.3 为原博客给的权重；它是一个严格适当评分规则，同时惩罚欠自信与过自信，作用见 [Brier 分数](/llm-training/loss-functions/brier-score)。

### 校准：按题型重拟合温度

自蒸馏决定了模型“答什么”，校准只决定它“有多自信”，不改变 argmax。训练完成后在公开测试之外的校准集上按题型重拟合温度：先用一半拟合、另一半确认；`choice` 得 $T = 10.9757 - 1.7016\ln n$（例如 $n=4$ 时 $T\approx 8.62$），`noul` 得 $T=10.732$。确认集 **ECE 0.123 → 0.030**；因为温度单调，准确率完全不变。原文还试过一并拟合「是/否」偏置校正，但校准集里这类题只来自一个数据集、证据太弱，加上后公开样本指数反而从 61.03 降到 60.72，于是放弃。

### 推理：v2.0 起低置信度倒序复读

- 服务时输入与训练时相同：question-first、≤3,000 token 两遍读取、一请求多题打包；
- 从 `Answer: (` 位置按 $\mathrm{softmax}(\mathrm{softcap}(\text{logits}) / T)$ 读出选项概率；
- **v2.0 起新增**：若某题的最高选项概率（置信度）< 0.6，就把选项顺序倒过来再读一次，与正序分布逐项平均。这个操作在**无训练的 FlexDM** 上是 −0.57 ~ −0.38 的负收益，但在训练过的 adapter 上变成正收益，且训练得越久收益越大——原文的解释是 LoRA 学到了选项位置/标签上的习惯，反序读一次能抵消这种习惯；因为只重读低置信题，延迟只小幅增加。

## 数据版本与训练配置

|  | ver 1.0 | ver 2.0 | ver 2.1 |
| --- | --- | --- | --- |
| 学习题数 | 90,007 | 115,249 | 180,101 |
| 平均训练 | 1 | 1 | 2（seed 0, 1） |
| 服务 rank / 强度 | 64 / 0.5 | 64 / 0.5 | 128 / 0.7 |
| 低置信倒序复读 | 无 | 有 | 有 |
| 公开指数（0.3） | 65.47 | 66.49 | **68.99** |

- **v1.0**：人工标注的公开数据 + 由代码计算标准答案的合成任务；
- **v2.0**：tasksource 上 359 个允许商用的来源；带 thinking 模式标签的知识/推理训练集；基座自己写的文档与问题；按评测工具包模拟器规则构造的设备控制题；不出现在公开测试曲目里的 POP909 和弦题；
- **v2.1**：补齐 v2.0 的弱项——基座自写的 744 条商品评论与 1,458 封钓鱼/正常邮件、代码生成的因果图与虚拟临床试验题、用 API-Bank 定义构造的“下一个调用哪个 API”题，并用同数据同配置换 seed 训练两次再拼接；
- **去重**：所有训练行与公开测试集 140,620 行做精确匹配、8-gram、长公共子串、短行模糊比较，重叠移除；不使用其他参赛者的输出。公开 benchmark 的官方 train split 在 v2.1 中只占 **1.6%**——曾启动过加入 36,000 条官方 train split 的训练，中途发现依赖 train split 的其他 Gemma LoRA 在 new-domain 上比训练前低 2.6~3.5，于是停止。
- **不赶工**：v1.0 之后有一次训练启动 3 分钟就停了——数据来源太窄、thinking 标签还没备齐；之后坚持数据全部准备好才开训。

## 值得记住的教训

- **LoRA 强度不是越大越好**：10K 题试训 $s=1$ 时 +0.42，90K 题全量 $s=1$ 时 **−0.66**，降到 $s=0.5$ 后 **+1.29**（详见架构部分的强度说明）。
- **数据污染会制造“否”偏置**：v2.0 钓鱼判定相对 FlexDM **−15.2**。钓鱼题本身没训练过，基座正逆序平均也没问题；最后定位到 spam / harmlessness 来源里“无危害/否定”的答案远多于基座比例，把所有 yes/no 判断往“否”推。v2.1 删掉 287 条这种否定答案使比例对齐基座，并补了自写邮件（正常邮件里不放共享文档链接和个人邮箱发件人），钓鱼判定回到 **+5.0**。
- **thinking 蒸馏确实能搬到单次前向**：只用 10,800 条带 thinking 标签的样本试训后，未见过的 800 题准确率 80.6→84.8（**+4.1**，90% 置信区间 +2.4~+5.9），计算题 **+9.2**；不过该试训也混有金标 CE，无法把收益完全归给 thinking 标签。
- **顺序平均只在训练过的模型上反转**：无训练的 FlexDM 上“低置信度倒序重读再平均”是负收益，在 LoRA 上变成正收益——读法技巧与权重训练会相互作用，不能把纯推理的结论直接外推到微调。
- **权重平均/拼接后要重拟合温度**：两个 seed 的拼接是对 $\Delta W$ 的精确平均，但概率缩放会随之变化，所以温度在最终 adapter 确定之后重新拟合，而不是沿用基座或中间检查点的温度。
- **分数预估**：v2.1 用公开样本估计的私有分是 71.60，实际 71.61，几乎命中；但同技能低估 0.69、新领域高估 0.88 恰好抵消，而且同样方法估计别的参赛作品平均高约 2 分，这次有运气成分。

## 结果

- **FlexDM**：Full **67.56**（same-skill 62.98 / new-domain 58.52）；公开指数 63.63；延迟 median 108.6 / mean 300.9 / p95 1,106 ms。刚上榜时在 224 个模型中排第 8、推理方法第 1；11 月 6 日榜（274 个模型）排第 22、推理方法第 2。
- **FlexDM-LoRA v2.1**：Full **71.61**，same-skill **66.36** / new-domain **62.57（全场第 2）**；公开指数 68.99（v1.0 65.47 → v2.0 66.49 → v2.1 68.99）；延迟 median 155 / mean 416 / p95 1,695 ms。11 月 6 日榜排第 4、LoRA 第 2。
- **相对收益**：从纯推理 FlexDM 到 v2.1，Full +4.05，new-domain +4.05，same-skill +3.38；换来的代价是服务延迟中位数从 108.6 ms 增至 155 ms（仍然远低于 1,000 ms 硬上限）。

## 原文

- [FlexDM 博客（韩文）](https://1000luca.github.io/blog/flexdm/)（有英文页 `/blog/flexdm/en/`）
- 代码：[github.com/1000luca/FlexDM](https://github.com/1000luca/FlexDM/tree/v1.0)（MIT）
- adapter：[FlexDM-LoRA-v2.1](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1) / [v2.0](https://huggingface.co/1000luca/FlexDM-LoRA-v2.0) / [v1.0](https://huggingface.co/1000luca/FlexDM-LoRA-v1.0)（CC BY-SA 4.0）
- 公开测试结果：[FlexDM](https://huggingface.co/datasets/1000luca/FlexDM-decision-index) · [FlexDM-LoRA v2.1](https://huggingface.co/datasets/1000luca/FlexDM-LoRA-v2.1-decision-index)
