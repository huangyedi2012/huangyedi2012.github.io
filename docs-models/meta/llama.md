---
sidebar_position: 2
title: LLaMA 系列：现代默认配方（2023–2024）
description: LLaMA/Llama 2/Llama 3 三代技术报告拆解——RMSNorm、SwiGLU、RoPE、无 bias 四件套如何成为全行业默认底座，GQA 与"数据重于架构"的转向，以及 15T tokens 训练的数据工程
keywords: [LLaMA, Llama 2, Llama 3, Herd of Models, RMSNorm, SwiGLU, RoPE, GQA, 默认架构, 开源模型, 技术报告]
---

# LLaMA 系列：现代默认配方（2023–2024）

:::note[为什么必读]
2026 年开源生态里被微调最多的两个底座——[Gemma](/models/gemma-4-31b) 和 [Qwen3.8](/models/qwen3-8-27b)——骨架都是 LLaMA 配方（外加各自的改进）。读懂它，等于拿到了读所有现代模型卡片的钥匙。
:::

2023 年 2 月 Meta 放出 LLaMA 权重后，"现代 Transformer 的默认配方"就此定型。它的贡献不是发明新机制——RMSNorm、SwiGLU、RoPE 在 2022 年的论文里都已存在——而是**用一份 65B 的消融证明：这套组合就是性价比最高的底座**。

## 三代演进表

| 模型 | 时间 | 尺寸 | 上下文 | 训练数据 | 关键变化 |
| --- | --- | --- | --- | --- | --- |
| LLaMA-1 | 2023-02 | 7 / 13 / 33 / 65B | 2048 | 1.0–1.4T tokens | 默认配方定型，65B 打赢 PaLM-540B（同数据量级） |
| Llama 2 | 2023-07 | 7 / 13 / 70B | 4096 | 2T tokens | 上下文翻倍；70B 引入 **GQA**；配 RLHF 的 chat 版 |
| Llama 3 | 2024 | 8 / 70B（后补 405B） | 8K（可外推 128K） | **15T tokens** | **GQA 全系标配**；词表 32K → 128K；8B 用 tied embeddings |

## 默认配方四件套

这四项从 LLaMA 起进入几乎所有开源模型的技术报告：

1. **RMSNorm（Pre-Norm）**：相比 LayerNorm 去掉均值中心化，少一次统计、少一份参数，训练稳定性相当。放在子层输入侧（Pre-Norm），深网络梯度更稳；
2. **SwiGLU 激活**：把 FFN 的 `x·W₁` 过 ReLU 换成门控双线性 `Swish(xW₁) ⊙ xW₃`。经验上同等参数量下质量更好；隐层维度按惯例取 **2/3**（让参数量与 4× ReLU 版持平）；
3. **RoPE 旋转位置编码**：把位置信息以旋转矩阵的形式注入 Q/K 点积，天然带相对位置性质，且**支持事后外推/插值**——GPT-3 时代"上下文锁死 2048"的问题由此解封，Llama 3 的 8K→128K 就是 RoPE 缩放；
4. **全线性层去 bias**：省参数、对量化更友好，几乎零损失。

对照 GPT-3 的改造点：位置编码（绝对 → RoPE）和归一化（LayerNorm → RMSNorm）都在这四件套里换了新零件。

## Llama 3 的两个转向

**数据重于架构。** Herd of Models 报告里架构改动其实不大——GQA 从 70B 下放到全系、词表扩到 128K、8B 用 tied embeddings——真正的跨越是**数据：15T tokens，约为 Chinchilla 最优配比的数倍**。"推理成本敏感时过度训练小模型"的路线至此成为共识（LLM 基础的 [Scaling Law](/llm-basics/scaling-law) 一文讲过这个取舍）。

**GQA 成为标配。** 多个 Q 头共享一组 K/V 头（Llama 3 为 8 组），KV cache 直接缩到 1/8。这是后来 [Mistral](/models/mistral)、Qwen、Gemma 全系跟进的原因——推理成本的大头在 KV cache 而不是参数量。

## 为什么它成了"默认底座"

1. **配方可复制**：四件套全是公开论文里的现成零件，小团队也能照单抓药；
2. **权重可下载**：LLaMA-1 泄露即爆火、Llama 2 商用授权——生态围绕权重长出来；
3. **尺寸梯度合理**：7/13/70B 覆盖单卡到多机，微调、量化、蒸馏各有起点。

2026 年读各家技术报告时，"与 LLaMA 的差异"至今仍是标准的描述框架——比如 [Qwen3.8 的 GDN 层](/models/qwen3-8-27b)会被描述为"把其中 N 层注意力换成线性注意力"。

## 原文

- Touvron et al., [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)（2023-02）
- Touvron et al., [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)（2023-07）
- Grattafiori et al., [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（2024-07）
