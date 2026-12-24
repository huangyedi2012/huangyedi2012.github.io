---
sidebar_position: 2
title: SFT：监督微调
description: SFT 怎么把基座变成会对话的模型——chat template 与 loss mask、数据质量为什么比数量重要（LIMA 的 1,000 条）、超参与灾难性遗忘、packing 与常见坑
keywords: [SFT, 监督微调, chat template, loss mask, 指令数据, LIMA, 灾难性遗忘, 全参微调, packing]
---

# SFT：监督微调——教模型"怎么说话"

:::note[前置]
[后训练综述](./overview.md)。损失函数还是熟悉的[交叉熵](../loss-functions/cross-entropy.md)，只是换了作用范围：只算在回答的 token 上。
:::

SFT（Supervised Fine-Tuning）= 在"指令 + 高质量回答"的数据上继续做下一 token 预测。模型在预训练里已经会说话，SFT 教的是**行为**：像助手一样回答、听指令、知道何时停止。InstructGPT 的结论至今成立：1.3B 的 SFT 模型在人类评测里能胜过 175B 的基座 GPT-3——后训练的杠杆比参数大得多。

## 数据长什么样：chat template

每条样本是一段多轮对话（system / user / assistant），套上 chat template 变成一条 token 序列：

```text
<|im_start|>system
你是一个乐于助人的助手。<|im_end|>
<|im_start|>user
法国首都是哪里？<|im_end|>
<|im_start|>assistant
法国的首都是巴黎。<|im_end|>
```

不同模型家族的模板不同（ChatML、Llama、Qwen 各有各的控制标记）。**训练和推理必须用同一个模板**——模板不一致是"微调完反而变笨"的头号原因。

### Loss mask：只对回答计损

关键细节：损失只算 assistant 的 token（含结束标记），prompt 部分只作为条件：

$$
\mathcal{L}_{\text{SFT}} = -\frac{1}{|y|}\sum_{t \in y} \log p_\theta\!\left(y_t \,\middle|\, x,\ y_{<t}\right)
$$

$x$ 是整段 prompt（system + user），$y$ 是 assistant 回复。不 mask 的话，模型浪费容量去学"怎么生成用户的问题"，还会学会抢话。**结束标记一定要放进标签**——模型"知道何时闭嘴"全靠它。多轮对话通常对所有 assistant 轮计损，或只对最后一轮。

## 数据：质量 > 数量

- **LIMA**（Zhou et al., 2023）是这一节的图腾：只用 **1,000 条**精选样本微调 65B，效果与数万条数据的产品相当。背后的"表面对齐假说"：对齐学的是**风格与行为**，知识与能力在预训练里已经具备；
- 实践规律：几十条打不过几千条精选；多样性的价值高于条数。让指令的任务类型、长度、难度覆盖真实使用分布；
- 造数据的常用路线：人工写种子 → 强模型扩充（self-instruct / Evol-Instruct）→ 人工或强模型质检 → 去重；
- **防止污染**：评测集里的题（包括改写版）绝不能混进训练数据。

## 训练配方

| 项 | 全参微调 | LoRA（见 [PEFT 篇](./peft.md)） |
| --- | --- | --- |
| 学习率 | 1e-5 ~ 2e-5（比预训练小一个量级） | 1e-4 ~ 2e-4（只训低秩增量） |
| epoch | 1~3，多了过拟合 | 1~5 |
| 数据量 | 万 ~ 百万级 | 几百 ~ 几万条 |

- **灾难性遗忘**：SFT 数据太窄（只聊单一话题）会侵蚀预训练能力。对策：混入一部分通用数据做 replay，或者用 LoRA 天然限制改动幅度；
- **packing**：把多条样本拼满上下文长度以省算力；样本之间要用 attention mask 隔离（否则互相"看到"会串味）；
- **看效果不只看 loss**：SFT 的 loss 下降不等于回答变好——loss 只反映拟合，要配人工评审或强模型评审。

## 常见坑

- 训练与推理模板不一致 → 输出混乱（头号坑）；
- 忘记 loss mask / 忘记 EOS → 模型学不会停、爱复述指令；
- 数据全是同一种语气和结构 → 输出单一、泛化差；
- 学习率过大 → 遗忘、胡言乱语；从 1e-5 起步，小步观察。

SFT 之后模型"会说话"了，但未必"说得让人满意"——偏好层面交给 [RLHF 与 PPO](./rlhf.md) 或 [DPO](./dpo.md)。

## 延伸阅读

- InstructGPT（Ouyang et al., 2022）——SFT 在 RLHF 流程里的位置
- LIMA: Less Is More for Alignment（Zhou et al., 2023）
- Alpaca / self-instruct（Wang et al., 2022）——强模型造指令数据的起点
- 站内：[损失函数专题](../loss-functions/overview.md)（CE、标签平滑在 SFT 里同样适用）· [PEFT：LoRA 与 QLoRA](./peft.md)
