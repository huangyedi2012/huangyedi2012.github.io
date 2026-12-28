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
| 读出 | `Answer: (` 末位隐状态 → tied 输出层取选项标签 logits → softcap 30 → 按选项数温度 T 做 softmax |
| 训练 | CE + 1.0 · KL（教师 = 冻结基座自己）+ 0.3 · Brier；LoRA rank 64（v2.1 拼接为 128）、7 个投影、dropout 0、lr 1e-4、1 epoch |
| 校准 | 事后按题型拟合 `T = 10.9757 - 1.7016 ln n`（choice，n 为选项数）；noul 为 `T = 10.732` |
| 数据 | v1.0 90,007 → v2.0 115,249 → v2.1 180,101 题（与公开测试集严格去重） |
| 结果 | FlexDM Full **67.56**；FlexDM-LoRA v2.1 Full **71.61**（same-skill 66.36 / new-domain 62.57，new-domain 全场第 2） |
| 榜单 | FlexDM-LoRA v2.1 **=3** · Full 71.61 / Public 68.99；FlexDM 纯推理 =7 · Full 67.56 |

## 先看一个贯穿全文的例子

下面直接用官网给出的结构化请求示例贯穿全文：一段笔记本电脑订单的 `state`，两个问题——`team` 是 `choice` 题（该转给哪个团队，选项是 `shipping` / `billing` / `tech`），`urgent` 是 `noul` 题（是否紧急，`true` / `false`）。这个例子的金标是 `team: billing`、`urgent: true`，但金标只用于训练和评测，不在模型输入里。

```json
{
  "state": "The laptop I ordered still hasn't arrived after a week. I think my card was charged twice, too.",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should this inquiry go to?",
      "criteria": {
        "shipping": "Delivery delays, lost packages",
        "billing": "Payments, refunds",
        "tech": "Product faults, how-to questions"
      }
    },
    "urgent": {
      "type": "noul",
      "instructions": "Does this inquiry need an answer today?",
      "criteria": { "true": "Money is at risk or a deadline applies", "false": "Otherwise" }
    }
  }
}
```

这段 `state` 很短，远低于 FlexDM 的 3,000 token 两遍读取阈值；`team` 有 3 个选项，所以读出时使用 n=3 对应的温度；`urgent` 是 `noul`，固定用 T=10.732。下面依次看这个 JSON 在不同阶段被处理成什么样子：question-first Prompt、两遍读取 Prompt、`Answer: (` 处的读出结果、LoRA 结构、训练监督与推理。

## 共同基座：Gemma 4 31B 的 60 层 decoder

两个方案都从 `google/gemma-4-31B-it` 出发，**不加新读出层、不生成文本、不修改注意力规则**。基座的关键配置如下（完整说明与部署注意见 [Gemma 4 31B 架构](/models/gemma-4-31b)）：

| 项目 | 配置 |
| --- | --- |
| 层数与类型 | 60 层 decoder：50 层 sliding-window + 10 层 global（第 5、11、…、59 层，每 6 层 1 个） |
| 隐藏维度 | hidden 5,376；MLP 21,504（GELU tanh）；RMSNorm `ε = 1e-6` |
| 注意力头 | 32 个 Q head；sliding 层 head_dim 256 / 16 个 KV head；global 层 head_dim 512 / 4 个 KV head |
| RoPE | sliding 层 `θ = 10^4`；global 层 `θ = 10^6`、partial rotary 0.25（proportional） |
| 窗口 | sliding 层窗口 1,024 token；60 层全部保持因果掩码 |
| 输出端 | 词表 262,144，embedding 与输出层 tied；final logit softcap 30 |
| global 层 K/V | `attention_k_eq_v = true`：V 复用 `k_proj` 的输出，没有独立 `v_proj` |
| 服务上限 | FlexDM 的 vLLM 配置最大 131,072 token；超长请求直接拒绝、绝不截断 |

两个方案的区别只在权重：**FlexDM 完全冻结基座**，只改 prompt 排布与读出；**FlexDM-LoRA 也冻结基座**，但给 60 层里的线性投影各加一条低秩旁路（ΔW），并用自蒸馏损失训练这些旁路。读出方式、`Answer: (` 位置、softcap 和温度公式两边完全一致。

## FlexDM：只改排布与读出，不改权重

FlexDM 不训练任何参数，工作发生在一次前向的**输入排布**和**读出位置**上。先看它怎样把同一个 JSON 排成 Prompt，再看它在哪读出、读出什么。

### question-first：问题清单前置

在普通的 decoder 布局里，`Context` 先出现，`Question` / `Options` 在最后。因为 60 层全部使用因果掩码，正文 token 在计算表示时只能看到它之前的 token，看不到后面才出现的问题与选项；模型必须先“无任务地”读完整段正文，再在最后几层才知道要判断什么。

FlexDM 的做法是在不改权重、不改注意力掩码的前提下，把本次请求的所有问题以清单形式放到正文前面，形成“问题清单 → 正文 → 本题与选项 → `Answer: (`”的固定布局。这样正文里的每个 token 从第一层起就能注意到题目指令，表示会按当前任务来组织；同一请求的多个问题各自生成一行 Prompt，共享问题清单和正文前缀，服务端可以用 prefix cache 复用这一段 KV，只在末尾展开各自的问题与选项。

渲染规则也是方法的一部分：`choice` 题按 `criteria` 的键顺序编号 `A/B/C`，每个选项写成 `key: description`；`noul` 题固定渲染成 no 和 yes 两个选项 `(A) no: ...`、`(B) yes: ...`，读出的是“是”的概率；选项保持请求顺序，不插入 benchmark 专用提示。以官网示例为例，`team` 行和 `urgent` 行分别渲染为（这里省略 chat template 头尾）：

`team` 行：

```text
Questions that will be asked about the context:
- Which team should this inquiry go to?
- Does this inquiry need an answer today?

Context:
The laptop I ordered still hasn't arrived after a week. I think my card was charged twice, too.

Question: Which team should this inquiry go to?
Options:
(A) shipping: Delivery delays, lost packages
(B) billing: Payments, refunds
(C) tech: Product faults, how-to questions
Answer: (
```

`urgent` 行：

```text
Questions that will be asked about the context:
- Which team should this inquiry go to?
- Does this inquiry need an answer today?

Context:
The laptop I ordered still hasn't arrived after a week. I think my card was charged twice, too.

Question: Does this inquiry need an answer today?
Options:
(A) no: Otherwise
(B) yes: Money is at risk or a deadline applies
Answer: (
```

`team` 行里只展开 `team` 的选项，`urgent` 行里只展开 `no/yes`；因为所有问题都已提前列在正文前，模型读正文时就能明确知道这段内容之后会被问什么。这种布局不改变模型能力上限，只改变任务信息进入注意力的时机。公开样本 2,000 请求上，仅这一改动就把样本指数从 **55.45 提到 61.03（+5.6）**。

### 读两遍：短请求的等效双向阅读

question-first 让正文能看到问题清单，但正文 token 仍然看不到当前这道题的选项和最终的 `Answer: (` 槽位；而对单个决策来说，问题与选项本身也决定了模型该如何组织正文表示。因果模型无法回看未来的 token，FlexDM 的替代办法是把同一份用户输入完整写两遍：第一份是“问题清单 + 正文 + 本题与选项”，接一句 `Read the same input again before answering:`，第二份原样重复，只在第二份末尾接 `Answer: (`。于是第二份里的每个 token 都能同时看到第一份的全部内容，最终答案位置间接获得了“正文先看问题、问题再看正文”的双向交互效果，而不需要修改注意力或权重。

这是拿 token 和解码延迟换双向性：完整重复会线性增加输入长度，而且第一份副本末尾随题目选项变化，导致第二份副本无法复用第一份的 prefix cache；请求越长、问题越多，重算正文的代价越大。因此 FlexDM 只对读一遍不超过 3,000 token 的短请求启用它，超过阈值的请求保持单遍读取——这是部署约束下的方法参数，不是模型结构。

以官网示例为例，`state` 很短，整个请求读一遍不超过 3,000 token，会命中两遍读取规则；下面以 `team` 行为例（`urgent` 行按同样规则重复）：

```text
Questions that will be asked about the context:
- Which team should this inquiry go to?
- Does this inquiry need an answer today?

Context:
The laptop I ordered still hasn't arrived after a week. I think my card was charged twice, too.

Question: Which team should this inquiry go to?
Options:
(A) shipping: Delivery delays, lost packages
(B) billing: Payments, refunds
(C) tech: Product faults, how-to questions

Read the same input again before answering:
Questions that will be asked about the context:
- Which team should this inquiry go to?
- Does this inquiry need an answer today?

Context:
The laptop I ordered still hasn't arrived after a week. I think my card was charged twice, too.

Question: Which team should this inquiry go to?
Options:
(A) shipping: Delivery delays, lost packages
(B) billing: Payments, refunds
(C) tech: Product faults, how-to questions
Answer: (
```

在这个短示例里，第二份副本让最终 `Answer: (` 先“读过一遍”正文、又在第二遍里重新经过正文，**等效于让正文被双向重读**。公开样本上再 **+1.79**，完整 FlexDM 到 **62.82**；选项顺序反转后 top-1 变化率从 9.19% 降到 7.21%。

**长度阈值来自 prefix cache 的代价**：一开始对所有请求读两遍，3 小时只完成 2,000 请求中的 402 个，一条长检索请求耗时 1,446 秒、比读一遍慢 28 倍——因为第一份副本结尾随题目选项变化，第二份副本无法复用第一份的 cache，题目数多时会把正文重算很多次。把上限收紧到 3,000 token 后兼顾收益与延迟；放宽到 6,000 token 分数几乎不变（62.92）却更慢。

不同 Prompt 组合与两遍读取长度阈值的对比如下（vLLM FP8，公开样本 2,000 请求；延迟为原文按套件权重折算的中位数 / 均值 / p80）：

| 读法组合 | 样本指数 | 相对基准 | 延迟中位数 / 均值 / p80 (ms) |
| --- | --- | --- | --- |
| 正文先（基准） | 55.45 | — | 73 / 190 / 240 |
| 问题先，读一遍 | 61.03 | **+5.58** | 77 / 235 / 261 |
| 问题先 + ≤3,000 token 读两遍（FlexDM） | **62.82** | +7.37（比问题先再 +1.79） | 145 / 412 / 621 |
| 问题先 + ≤6,000 token 读两遍 | 62.92 | +7.47（比 FlexDM 仅 +0.10） | 154 / 499 / 685 |

原文把问题先行的增益记为 +5.6、两遍读取的增益记为 +1.79；阈值从 3,000 放宽到 6,000 token 只多 0.10 分、延迟却更高，所以最终停在 3,000。表中延迟是原文按公开套件权重折算的值，与后文榜单官方设备的中位数口径不同。

### 读出头：把决策变成选项标签上的概率分布

对结构化决策，程序真正需要的是每个选项的概率，而不是一段自然语言答案。FlexDM 因此不新增模块，也不让模型生成 token，而是把任务改写为“在 `Answer: (` 槽位做一次单步分类”：取该位置末位隐状态 h，经基座自己的 tied 输出层投影到词表，只保留本题 K 个选项标签（选项数不超过 10 时用 A–J；更宽时每个选项用单独的单 token 标签，最多 255 个）对应的 logits。`noul` 题同样渲染成 no / yes 两项，最终只返回“是”的概率。这样输出天然是合法选项集合上的分布，不需要解析、校验或重试，也不会出现格式错误。

读出分两步：先过基座保留的 final logit softcap 30，再按题型选择温度 T，在 K 个选项标签上做 softmax。softcap 保证 logits 落在 -30 到 30 之间，温度控制分布的锐度；温度只在事后校准阶段拟合，不改变选项排序，因此不影响准确率，只改变概率是否诚实。对选项数 n，`choice` 的温度是 `T = 10.9757 - 1.7016 ln n`，`noul` 固定 `T = 10.732`。公式为：

$$
\tilde z_{\ell_k} = 30\tanh\!\left(\frac{z_{\ell_k}}{30}\right), \qquad
p_\theta(k) = \frac{\exp(\tilde z_{\ell_k}/T)}{\sum_{j=1}^{K}\exp(\tilde z_{\ell_j}/T)}
$$

用 JSON 里的 `team` 题作数值示例：假设模型在 `Answer: (` 处给出 `A/B/C` 三个标签的原始 logits 为 `[19, 25, -1.7]`，K=3，`choice` 温度套公式得 T_choice(3) = 10.9757 - 1.7016 ln 3 ≈ 9.1063。逐步计算如下（下表保留 4 位小数，官网 answer 中概率四舍五入到两位）：

| 步骤 | A（shipping） | B（billing） | C（tech） |
| --- | --- | --- | --- |
| 原始 logits z | 19.0000 | 25.0000 | -1.7000 |
| softcap 30·tanh(z/30) | 16.8103 | 20.4679 | -1.6982 |
| 除以温度 z/T | 1.8460 | 2.2477 | -0.1865 |
| softmax 概率 p | 0.3809 | **0.5692** | 0.0499 |

例如 B（`billing`）的 softcap 是 30·tanh(25/30) ≈ 20.4679，除以 T 后为 2.2477；三个指数分别约为 6.3345、9.4655、0.8299，归一化后 B 的概率为 9.4655 / (6.3345 + 9.4655 + 0.8299) ≈ 0.5692。四舍五入到两位后就是官网 answer 里的 `shipping 0.38`、`billing 0.57`、`tech 0.05`，所以 `choice` 是 `billing`。

`urgent` 是 `noul` 题，用固定温度 T=10.732 对 `no` / `yes` 两个标签读出，输出只保留“是”的概率（官网示例为 0.81）。把两道题的结果按官网格式整理成 JSON 就是：

```json
{
  "team": {
    "type": "choice",
    "choice": "billing",
    "probabilities": { "shipping": 0.38, "billing": 0.57, "tech": 0.05 }
  },
  "urgent": {
    "type": "noul",
    "noul": 0.81
  }
}
```

注意输出里的 `choice` 是 `criteria` 的键 `billing`，不是字母 `B`；字母只是 Prompt 里给模型读写的标签，读出后按 `criteria` 的键顺序映射回去。

其中 K 是本题选项数，概率只在本题 K 个标签上归一、不对全词表做 softmax。`noul`（是/否）题走同一套读出，只是固定 T=10.732；`choice` 题的温度随选项数 n 变化，见下文[校准](#校准按题型重拟合温度)。温度只缩放分布、不改变 argmax，所以不影响准确率。

### 服务实现与无效尝试

方法能否成立取决于它能否在延迟约束下稳定服务。FlexDM 的实现围绕“一次 prefill 完成读出”展开：不生成文本、不截断输入，共享可复用的前缀，并把所有数值口径固定在同一套读法上。尝试过的其他读法都必须在同一套 2,000 请求样本上超过噪声阈值才保留；低于约 0.5 的差异按噪声处理。

- **vLLM 0.30**：加载时做 FP8（block 量化），一请求内多个问题共享正文到该位置的 prefix cache；最大 131,072 token。vLLM 返回的是 **softcap 之后的 logprob**，与 transformers 引擎（softcap 前）数值不同——按「是」的概率排序的检索题曾因此高出 3~4.5 分，后来 LoRA 训练损失也固定用这个读出值。
- **数值一致性**：FP8 与 bf16 的 top-1 一致率 98.98%；官方复现一致率 100.00%（831 行）；公开套件 140,178 行无错误跑完。官方设备上延迟中位数 108.6 ms / 均值 300.9 ms / p95 1,106 ms（研究室的限功耗 Max-Q GPU 上为 146 / 403 / 534 ms）。
- **试过但没用**：低置信度逆序重读（−0.57 ~ −0.38，且只在扫过 5% 比例的同一批样本上才有效）、全题两序平均（−0.58）、选项循环移位（−0.62 ~ −0.25）、短请求读三遍（−0.95）、用只读问题的概率消选项偏置（−0.90 ~ −0.13）、在问题之间共享第二份副本（−0.88）。重跑发现仅改变一次处理 token 数就能让样本指数波动约 0.5，因此 0.5 以内视为噪声。
- **外部复现**：代码以 MIT 公开后，另一支 LoRA 团队 KnowLine 直接在原权重上套用了 FlexDM 的两遍读取，Qwen 35B-A3B 的 new-domain **+6.16**、Gemma 26B-A4B **+5.28**、4B **+3.26**；35B 的 Full 从 61.20 升到 65.77，榜位 37→21。

## FlexDM-LoRA：冻结基座 + 7 个投影上的低秩旁路

FlexDM-LoRA 在 FlexDM 的读法上加入训练，但有三件事始终不变：**基座权重冻结、输入排布不变、读出头不变**。新增的只有每层线性投影旁的一条低秩增量，以及直接监督读出概率的自蒸馏损失；训练完成后再做温度校准与服务时的推理。

| 环节 | 做法 | 目的 |
| --- | --- | --- |
| 结构 | 60 层 × 7 个线性投影挂 LoRA，其余全部冻结 | 用尽量少的可训练参数改变读出行为 |
| 训练 | 服务同款 FlexDM 输入 + 打乱选项顺序，教师为同一冻结基座 | 让学生直接对齐服务时的读出分布 |
| 校准 | 训练后在独立校准集上按题型重拟合温度 | 让输出概率的置信度诚实，不改变答案 |
| 推理 | 同一套读出；v2.0 起低置信题倒序再读一次并平均 | 抵消 LoRA 学到的选项位置或标签习惯 |

### 结构：注入点与低秩旁路

#### 注入哪些投影

- **覆盖**：60 层 decoder 的 7 个线性投影——注意力里的 `q_proj`、`k_proj`、`v_proj`、`o_proj`，以及 MLP 里的 `gate_proj`、`up_proj`、`down_proj`。
- **冻结**：基座权重、RMSNorm、embedding 与输出层全部不动。
- **训练超参**：rank 64、dropout 0、lr 1e-4、1 epoch。

选这 7 个投影，是因为它们覆盖了注意力和 MLP 两条主要计算路径；冻结其余参数则把可训练容量限制在低秩旁路上，降低过拟合并控制服务成本。

#### 低秩旁路公式

对每个投影：

$$
y = Wx + s \cdot BAx = (W + s\Delta W)x, \qquad \Delta W = BA
$$

其中 A 是 `r×d` 矩阵，B 是 `d×r` 矩阵。关键是 **s 的作用时机**：

- **训练时**：前向使用完整 ΔW，等价于 s=1；s 不是训练超参数，不参与梯度更新。
- **服务时**：s 套在学好的增量外面，按预设规则选：s=0 退回冻结基座，s=1 使用完整更新，s=0.5 只用一半增量。
- **版本取值**：v1.0 / v2.0 用 rank 64、s=0.5；v2.1 用 rank 128、s=0.7。各版本数据规模与完整配置见下文[数据版本与训练配置](#数据版本与训练配置)。

把投影缩成 d=2、rank r=1 看一个 2×2 例子。设 W=I₂，输入 x=[1,2]ᵀ，LoRA 学得 A0=[1,0]、B0=[2,0]ᵀ，于是

$$
\Delta W_0 = \begin{bmatrix}2&0\\0&0\end{bmatrix},\qquad
Wx = [1,2]^\top,\qquad
\Delta W_0x = [2,0]^\top.
$$

| 情形 | s | 结果 y |
| --- | --- | --- |
| 训练时 | 1 | `Wx + ΔW0x = [3, 2]` |
| 服务时 | 0.5 | `Wx + 0.5·ΔW0x = [2, 2]` |
| 服务时 | 0 | `Wx = [1, 2]`（等于没用 LoRA） |

s 只缩放已经学好的增量，不改变 A、B 的训练过程。

#### 为什么 s 不是越大越好

- 10K 题试训 adapter：s=1 时公开样本 **+0.42**。
- 9 万题全量训练约 31 小时：s=1 时反而 **−0.66**（POP909 48.3→22.5、钓鱼判定 94.9→74.4、设备控制 80.0→62.5）。
- 同一个 adapter 降到 s=0.5 后：变 **+1.29**，知识推理五任务平均 +3.58。

原文的解释是全量微调式的 LoRA 更新里混着有害方向；缩放整个 ΔW 能保留收益、压住破坏。

### 双 seed 拼接：v2.1 的 rank-128 从哪来

v2.1 用相同数据与配置训练两个 seed，各得 rank 64 的 `ΔW_k = B_k A_k`。拼接的目的不是再训练一个更大的 adapter，而是**把两次独立训练的增量精确平均，再打包成一个可服务的低秩更新**：

$$
\tfrac{1}{2}B_0A_0 + \tfrac{1}{2}B_1A_1
= \begin{bmatrix}\tfrac{1}{2}B_0 & \tfrac{1}{2}B_1\end{bmatrix}
  \begin{bmatrix}A_0 \\[2pt] A_1\end{bmatrix}.
$$

用 2×2、rank 1 的 toy 矩阵写开：`A0=[1,0]`、`B0=[2,0]ᵀ` 给出 `ΔW0=diag(2,0)`，`A1=[0,1]`、`B1=[0,3]ᵀ` 给出 `ΔW1=diag(0,3)`。拼接后的两个因子是

$$
B_{\text{new}}=\begin{bmatrix}1&0\\0&1.5\end{bmatrix},\qquad
A_{\text{new}}=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad
B_{\text{new}}A_{\text{new}}=\tfrac12(\Delta W_0+\Delta W_1).
$$

- 两个 B 块各乘 ½，表示对两个增量取平均。
- 拼接后的 `W' = W + s·ΔW_rank128` 与把两个 rank-64 adapter 各自以 `s/2` 加回去等价，也可以不合并、直接上传到 vLLM 由服务端加载。
- v2.1 服务时取 s=0.7，相当于两个 seed 的原始增量各按 `0.7 / 2 = 0.35` 的强度生效。
- **v2.1 不是直接训练的 rank-128**：训练时始终是两个独立的 rank-64 adapter（seed 0 / 1），拼接只发生在训练完成之后。直接训练 rank-128 与分别训练两个 rank-64 再拼接并不等价——前者走单条优化轨迹，后者是对两次独立训练结果做精确权重平均，再表示成一个 rank-128 的等效 adapter。

### 训练：冻结基座自蒸馏

自蒸馏把**读出分布**当作监督对象：学生和教师使用同一套 FlexDM 输入、同一温度和同一读出位置，损失直接比较概率与金标，而不是比较生成的 token。

- **教师**：同一份冻结基座，不引入第二个模型。
- **输入**：与服务时一致——question-first 排布、≤3,000 token 读两遍、一请求多个问题一起读。
- **唯一新增**：每个问题的选项顺序独立打乱，防止模型记选项位置。
- **损失位置**：直接加在服务时读取的选项概率 `p_θ` 上，原文注明使用与服务时相同的温度。

$$
\mathcal{L} = \mathrm{CE}(y, p_\theta) + 1.0 \cdot D_{\mathrm{KL}}(p_{\text{teacher}} \,\|\, p_\theta) + 0.3 \cdot \mathrm{Brier}(y, p_\theta)
$$

| 损失项 | 权重 | 作用 | 教师 / 标签信号 |
| --- | --- | --- | --- |
| CE | 1.0 | 把正确选项的概率推高 | 硬标签 y |
| KL | 1.0 | 让学生的整体分布对齐冻结教师 | 大多数题：基座按 FlexDM 排布读正序和倒序，两份选项概率分布逐项平均；计算 / 推理题（v2.0 起）：基座在 thinking 模式下作答得到的答案分布 |
| Brier | 0.3 | 同时惩罚欠自信与过自信 | 硬标签 y；严格适当评分规则，说明见 [Brier 分数](/llm-training/loss-functions/brier-score) |

大多数题用正逆序平均，是把基座已有的校准与知识留在学生里；计算 / 推理题用 thinking 教师，则是让服务时不思考的学生吸收思考带来的收益。

#### 一条训练样本的损失怎么算

假设某条训练样本按前面的方式渲染后，正确选项是 `billing`（按 `criteria` 顺序对应标签 B、索引 1；每条样本的选项顺序会独立打乱），学生当前读出 `p_θ = [0.62, 0.27, 0.11]`，冻结教师给出软分布 `p_teacher = [0.55, 0.35, 0.10]`。这条样本的监督信号可以写成：

```json
{
  "gold": "billing",
  "student": {"shipping": 0.62, "billing": 0.27, "tech": 0.11},
  "teacher": {"shipping": 0.55, "billing": 0.35, "tech": 0.10}
}
```

这个例子里学生还把错误项 `shipping` 排在最高，三项损失分别计算如下：

$$
\mathrm{CE}(y,p_\theta) = -\ln p_\theta(\text{billing}) = -\ln 0.27 \approx 1.3093,
$$

$$
D_{\mathrm{KL}}(p_{\text{teacher}}\,\|\,p_\theta)
= 0.55\ln\frac{0.55}{0.62}
+ 0.35\ln\frac{0.35}{0.27}
+ 0.10\ln\frac{0.10}{0.11}
\approx 0.0154,
$$

$$
\mathrm{Brier}(y,p_\theta)
= (0.62-0)^2 + (0.27-1)^2 + (0.11-0)^2
\approx 0.9294,
$$

$$
\mathcal{L}
= 1.3093 + 1.0\times0.0154 + 0.3\times0.9294
\approx 1.6036.
$$

这里 CE 最大，因为正确项 `billing` 只拿到 0.27；Brier 也明显大于 0，因为分布离 one-hot 的 `billing` 还很远；KL 只衡量学生与教师差多少，这里两者形状接近，所以只有 0.0154。训练时三项一起回传：CE 和 Brier 把正确项 `billing` 往上推，KL 则约束学生整体形状不要偏离教师太远，避免只追硬标签而过度自信。

### 校准：按题型重拟合温度

自蒸馏决定了模型“答什么”，校准只决定它“有多自信”，不改变 argmax。温度缩放的做法是：对校准集中的每道题，用读出阶段的 softcap 后 logits 按温度 T 算选项概率

$$
p_T(k \mid x_i) = \frac{\exp(\tilde z_{\ell_k}/T)}{\sum_{j=1}^{K_i}\exp(\tilde z_{\ell_j}/T)},
$$

再用正确选项 y_i 的负对数似然拟合温度：

$$
T^* = \arg\min_T \sum_{i=1}^{N} -\ln p_T(y_i \mid x_i).
$$

`choice` 题把 T 参数化为选项数 n 的函数 `T(n) = a + b ln n`，用校准集拟合出 a、b（下限 0.05）；`noul` 题拟合单个常数温度。训练完成后在公开测试之外的校准集上按题型重拟合，先用一半拟合、另一半确认：

| 题型 | 温度 T | 说明 |
| --- | --- | --- |
| `choice` | `T = 10.9757 - 1.7016 ln n` | n 为选项数；例如上面的 `team` 题 n=3 时 T≈9.1063，n=4 时 T≈8.62 |
| `noul` | `T = 10.732` | 固定温度，不随题目变化 |

确认集 **ECE 0.123 → 0.030**；因为温度单调，准确率完全不变。原文还试过一并拟合「是 / 否」偏置校正，但校准集里这类题只来自一个数据集、证据太弱，加上后公开样本指数反而从 61.03 降到 60.72，于是放弃。

### 推理：服务时怎么读

- 输入与训练时相同：question-first、≤3,000 token 两遍读取、一请求多题打包。
- 读出：在 `Answer: (` 位置按 `softmax(softcap(logits) / T)` 得到选项概率。
- **v2.0 起新增**：若某题的最高选项概率（置信度）< 0.6，就把选项顺序倒过来再读一次，与正序分布逐项平均。
  - 例如上面的 `team` 题最高概率是 `billing` 的 0.5692（官网显示 0.57），低于 0.6，所以到 v2.0 会把选项倒成 `tech`、`billing`、`shipping` 再读一次；读出后按 `criteria` 键对齐回 `shipping` / `billing` / `tech` 的顺序，再与正序分布逐项平均。
  - `urgent` 的“是”概率是 0.81，最高选项概率高于 0.6，不触发复读。
  - 这个操作在**无训练的 FlexDM** 上是 −0.57 ~ −0.38 的负收益，但在训练过的 adapter 上变成正收益，且训练得越久收益越大——原文的解释是 LoRA 学到了选项位置 / 标签上的习惯，反序读一次能抵消这种习惯；因为只重读低置信题，延迟只小幅增加。

### 部署注意：vLLM 的 v_proj 坑

Gemma 4 的 10 个 global 层没有独立 `v_proj`，V 直接复用 `k_proj` 的输出。transformers 里给 `k_proj` 挂的 LoRA 会同时改变 K 和 V，但 vLLM 会单独走 `v_proj` 的 LoRA；因此**服务用的副本必须把 global 层 `k_proj` 的 LoRA 复制一份到 `v_proj`**。漏掉这一步不会有任何报错，只会让训练过的一部分变化静默消失。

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

- **LoRA 强度不是越大越好**：10K 题试训 s=1 时 +0.42，90K 题全量 s=1 时 **−0.66**，降到 s=0.5 后 **+1.29**（详见上文「为什么 s 不是越大越好」）。
- **数据污染会制造“否”偏置**：v2.0 钓鱼判定相对 FlexDM **−15.2**。钓鱼题本身没训练过，基座正逆序平均也没问题；最后定位到 spam / harmlessness 来源里“无危害/否定”的答案远多于基座比例，把所有 yes/no 判断往“否”推。v2.1 删掉 287 条这种否定答案使比例对齐基座，并补了自写邮件（正常邮件里不放共享文档链接和个人邮箱发件人），钓鱼判定回到 **+5.0**。
- **thinking 蒸馏确实能搬到单次前向**：只用 10,800 条带 thinking 标签的样本试训后，未见过的 800 题准确率 80.6→84.8（**+4.1**，90% 置信区间 +2.4~+5.9），计算题 **+9.2**；不过该试训也混有金标 CE，无法把收益完全归给 thinking 标签。
- **顺序平均只在训练过的模型上反转**：无训练的 FlexDM 上“低置信度倒序重读再平均”是负收益，在 LoRA 上变成正收益——读法技巧与权重训练会相互作用，不能把纯推理的结论直接外推到微调。
- **权重平均/拼接后要重拟合温度**：两个 seed 的拼接是对 ΔW 的精确平均，但概率缩放会随之变化，所以温度在最终 adapter 确定之后重新拟合，而不是沿用基座或中间检查点的温度。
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
