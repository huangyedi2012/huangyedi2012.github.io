---
sidebar_position: 2
title: GPT-3：稠密 Decoder 与上下文学习（2020）
description: 大模型时代的架构起点——GPT-3（175B 稠密 decoder-only）的技术报告拆解：96 层布局、交替稀疏注意力、绝对位置编码，以及"不改架构、只改规模"带来的 in-context learning
keywords: [GPT-3, GPT-2, Language Models are Few-Shot Learners, in-context learning, 上下文学习, 稀疏注意力, decoder-only, 稠密模型, 技术报告]
---

# GPT-3：稠密 Decoder 与上下文学习（2020）

:::note[为什么从它开始]
2026 年的旗舰与 GPT-3 的共同点依然是最多的：decoder-only、自回归、预训练 + 对齐。讲清 GPT-3，后面的每一篇都是在"改它的某个部件"。
:::

GPT-3 的技术报告《Language Models are Few-Shot Learners》是大模型时代真正的开篇。它验证了一件事：**架构不动、只堆规模，能力会以另一种方式出现**——不微调、不给梯度，把几个例子贴在提示词里，模型就能照着做（in-context learning，ICL）。

## 家族演进表

| 模型 | 时间 | 参数量 | 层数/宽度 | 上下文 | 关键点 |
| --- | --- | --- | --- | --- | --- |
| GPT-1 | 2018-06 | 117M | 12 层 / 768 | 512 | decoder-only + 无监督预训练的可行性验证 |
| GPT-2 | 2019-02 | 1.5B | 48 层 / 1600 | 1024 | "语言模型是无监督多任务学习者"，zero-shot 初现 |
| **GPT-3** | 2020-05 | **175B** | **96 层 / 12288** | **2048** | ICL：few-shot 无需梯度更新；300B tokens 训练 |

## 架构细节

GPT-3 基本沿用 GPT-2 的框架，只做规模放大：

- **稠密 decoder-only**：96 层，模型宽度 12,288，96 个注意力头，FFN 隐层 4× 宽度（49,152）；
- **Pre-LayerNorm**：层归一化放在子层输入侧（GPT-2 起）。原始 Transformer 的 Post-LN 把归一化挡在梯度回路上，层数一深训练就不稳；Pre-LN 让每个子层自带恒等通路，梯度可以无损直达底层——"深网络能训"由此解封。这颗零件后来被 [LLaMA](/models/meta/llama) 换成更便宜的 RMSNorm，但"放输入侧"的布局沿用至今；
- **绝对位置编码**：可学习的绝对位置向量，**上下文锁死 2048**——这是它留给后人最明显的两个"改造点"之一；
- **交替稀疏注意力**：部分层用 Sparse Transformer 式的**局部带状稀疏注意力**替代稠密注意力（局部窗口 + 固定步长的远距连接），在 96 层的规模下压长序列成本；
- **训练**：约 300B tokens，批量约 320 万 token。

## 上下文学习：架构没变，能力变了

报告的核心发现按 zero-shot → one-shot → few-shot 递进：任务以自然语言描述 + 若干示例直接拼进上下文，**不做任何参数更新**。few-shot 在翻译、常识推理、算术等任务上随模型规模显著爬升。

两个后续影响极大的观察：

1. **涌现**：很多能力（多步算术、词素任务）在小模型上接近随机，过了某个规模突然出现——"scaling 出能力"由此成为行业信条；
2. **ICL 是推理时行为，不是架构特性**：它不需要改任何模块，只要求模型足够大、数据足够多。这也解释了为什么后来三年的架构创新都集中在"让同样的事更便宜"上。

## 它留下的三个改造点

| GPT-3 的局限 | 后来的答案 |
| --- | --- |
| 上下文 2048 + 绝对位置编码，无法外推 | **RoPE + 外推/插值**（LLaMA 起，见[下一篇](/models/meta/llama)） |
| 稠密 FFN，推理成本随参数量线性走 | **稀疏 MoE**（Mixtral、DeepSeek-V2，见[第三、四篇](/models/mistral)） |
| 只有预训练，输出不听指令 | **RLHF 对齐**（InstructGPT，2022-03——架构同样没变，变的又是训练） |

一句话总结这条脉络：**2020 年之后的关键词几乎都不是"新架构"，而是"同样的架构，更便宜、更长、更听话"**。这也是为什么 GPT-3 之后的所有经典都值得按部件对照着读。

## 原文

- GPT-3 报告：Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)（NeurIPS 2020）
- GPT-2 报告：Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（OpenAI, 2019）
- 涌现现象的后续研究：Wei et al., [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682)（2022）
