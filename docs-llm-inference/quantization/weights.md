---
draft: true
sidebar_position: 3
title: 权重量化方案：GPTQ、AWQ、GGUF 与 FP8
description: 主流权重量化方案各自的做法与取舍——GPTQ 的逐列误差补偿、AWQ 的按激活保护显著通道、GGUF / llama.cpp 的 k-quants 与混合精度、FP8 的近乎无损、免校准的动态量化；质量怎么评、该选哪一档（4 / 5 / 6 / 8-bit），以及一张"显存预算 → 精度档位"的选型表
keywords: [GPTQ, AWQ, GGUF, llama.cpp, FP8, 权重量化, W4A16, k-quants, Q4_K_M, 校准数据, 量化质量, 量化选型, bitsandbytes, Marlin, 权重压缩]
---

# 权重量化方案：GPTQ、AWQ、GGUF 与 FP8

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同分类的《量化原理：数值格式、缩放因子与粒度》（规划中）。
- **要回答的问题**：同是 4-bit，GPTQ 和 AWQ 差在哪、哪个更稳？Q4_K_M 里的 K 和 M 是什么意思？什么时候必须 8-bit 以上？量化后哪些能力先掉（数学、代码、长上下文）？
- **与站内其他文章的分工**：哪种格式能被哪个引擎跑，见同专题《推理框架与部署选型》（规划中）；在量化模型上做微调见 [参数高效微调](/llm-training/fine-tuning/peft)。

## 大纲（建议）

1. 两种思路：补偿误差（GPTQ）与保护显著通道（AWQ）
2. GPTQ：基于 Hessian 的逐列更新、校准集的选取、易碎点（某些模型会崩）
3. AWQ：按激活幅度缩放权重通道、不需要反向传播、对硬件友好
4. GGUF / llama.cpp：k-quants 家族（Q4_K_M 这类命名的读法）、按层混合精度、CPU 与端侧友好
5. FP8：权重与激活都用 FP8，接近无损、需要硬件支持
6. 动态量化：bitsandbytes 一类免校准方案
7. 质量评估：困惑度之外要看的——数学、代码、长上下文、指令遵循；"模型越大越耐压"
8. 选型表：显存预算 → 精度档位

## 参考材料

- Frantar et al., 2022, GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
- Lin et al., 2023, AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration
- llama.cpp 文档：GGUF 量化类型；vLLM、TensorRT-LLM 的 FP8 文档
- Dettmers et al., 2023, QLoRA（bitsandbytes 的 NF4）
