---
sidebar_position: 1
title: Gemma 4 31B 架构
description: Google 的开源旗舰基座：60 层混合注意力（10 global 双向能力 + 50 sliding-window 因果）、head dim 512、logit softcap，以及决策模型社区在它身上做的改造
keywords: [Gemma 4, Gemma 4 31B, 混合注意力, sliding-window, global attention, head dim 512, softcap, Karpo, Sieve]
---

# Gemma 4 31B 架构

Gemma 4 是 Google 的开源模型家族，决策模型社区一半以上的强模型都建在它的 31B 旗舰上。家族尺寸：**E2B / E4B / 12B / 26B-A4B / 31B**（31B 为稠密旗舰，26B-A4B 为 4B 激活的稀疏版），每档另有 `-it` 指令微调版。

| 项目 | 内容 |
| --- | --- |
| 开发者 | Google |
| 旗舰 | Gemma 4 31B（稠密） |
| 层数 | **60 层 decoder = 10 global attention + 50 sliding-window** |
| 注意力 | global 层 head dim 512；sliding-window 窗口 1,024 token |
| 输出 | embedding 与输出层 tied；final logit softcap |
| 许可 | **Gemma 条款**（非 Apache，商用需自行确认） |

## 混合注意力：10 + 50

60 层不是一种注意力，而是两种交替协作：

- **10 个 global 层**：head dim 512（远超 FlashAttention 默认支持的 256），每个 token 可以读它被允许读的**全部**上下文——这一层负责"全局理解"，也是长序列下注意力成本与 KV 显存的主要来源；
- **50 个 sliding-window 层**：每个 token 只读最近 **1,024** 个 token（因果），成本恒定——负责"局部细节"。

这样设计的效果：无论序列多长，83% 的层（50/60）注意力成本都是常数；昂贵的全局交互只发生在 10 层里。

**全局层可以双向化**是决策模型社区最爱做的改造：Sieve 训练/推理都把 10 个 global 层改成双向（sliding-window 保持因果）；Karpo 的 branch attention 同样构建在这 10 层上；Strands v2 的 prefix-bidirectional 也是同一思路——共享 state 前缀在 global 层里被双向读取。消融数据支持这种改造：GLiDE 的实验里"双向化 + 软目标"比纯因果基线高约 2.2 分。

## logit softcap

输出 logits 前的最后一步：$z \mapsto 30 \cdot \tanh(z/30)$——小数值几乎不变，大数值被平滑压向 ±30。排序不变、数值有界、概率到不了严格的 0/1。决策模型的读出头普遍**保留**这个 softcap（Karpo、kudhab），让读出头从第 0 步起就与基座的数值行为一致。详见[读出头一节](/jev/open-source/karpo-decision-31b#读出头直接读出选项概率)。

## 工程坑（自己部署时要知道）

- **vLLM 下 global 层没有独立 v_proj**：Gemma 4 的 10 个全局注意力层里，V 直接来自 k_proj 的输出。给 k_proj 挂 LoRA 后，serving 副本要手动把 k_proj 的 adapter 复制到 v_proj，否则训练与推理不一致（FlexDM 踩过的坑）。
- **head dim 512 没有现成 fused kernel**：FlashAttention 不支持，RTX PRO 6000 上会回退到 memory-efficient attention 并在长请求时占掉一半 GPU 时间——Karpo 为此自写了 Triton flash-attention 前向（global attention 提速 1.8–2×，32k 请求 10.4s → 8.0s）。
- **全参微调只动 linear projections**：Sieve 与 Karpo 都只训练 60 层 decoder 的 linear projections（约 29.3B 参数），token embedding（与输出层 tied）和所有 norm 冻结。

## 谁在用它

榜前 15 名里 Gemma 系占一半以上：

| 决策模型 | 基座用法 |
| --- | --- |
| [Karpo Decision 31B](/jev/open-source/karpo-decision-31b) | 全参微调（RSI + Model Fusion） |
| [Sieve-31B-v4](/jev/open-source/sieve-31b-v4) | 全参微调 + 10 层双向化 |
| [kudhab](/jev/open-source/kudhab) | 两个 -it 微调的 merge 再蒸馏 |
| [FlexDM-LoRA](/jev/open-source/flexdm) | gemma-4-31B-it 上的 LoRA |
| [Strands Decider v2](/jev/open-source/strands-decider-v2) | 全家族（E2B–31B）LoRA r64 |

:::caution[许可]
Gemma 系权重受 **Gemma 使用条款**约束（不是 Apache-2.0），商用部署前需要自行核对条款——这也是不少团队把基座换成 Qwen 的直接原因。
:::

与 Qwen3.8 的架构对比（混合注意力路线之争），见 [Qwen3.8-27B 与 Qwen3.5 系列](./qwen3-8-27b.md)。

## 原文

- Gemma 4 Technical Report（arXiv:2607.02770）
- 各尺寸权重：HF [MachinePulseAI/karpo-decision](https://huggingface.co/collections/MachinePulseAI/karpo-decision) 等下游模型卡内含基座链接
