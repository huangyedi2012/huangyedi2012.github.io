---
draft: true
sidebar_position: 5
title: 读懂 config.json：参数量与显存速算
description: 拿到一个模型先看"体检表"——hidden_size、层数、注意力头与 KV 头、中间维度、词表、tie_word_embeddings、rope_theta、max_position_embeddings 各是什么；只用 config 手算参数量、权重显存与每 token 计算量，一眼看出它是稠密还是 MoE、KV Cache 有多大
keywords: [config.json, 模型配置, hidden_size, num_attention_heads, num_key_value_heads, intermediate_size, tie_word_embeddings, rope_theta, max_position_embeddings, 参数量计算, 显存估算, 模型卡, KV Cache]
---

# 读懂 config.json：参数量与显存速算

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Transformer 架构](../transformer.md)；本分类的《注意力的省法》《混合专家》（规划中）。
- **要回答的问题**：`num_key_value_heads` 比 `num_attention_heads` 小说明什么？`intermediate_size` 为什么不是整数倍？权重占多少 GB、压到 4-bit 后占多少？"激活 3B 的 30B MoE"每个 token 的计算量是多少？
- **与站内其他文章的分工**：本篇是「架构进阶」的收尾，把前三篇的零件落到一张真实配置上。硬件侧的算力与带宽见同专题的《算力基础》（规划中）。

## 大纲（建议）

1. 一份真实 config 长什么样：挑一个开源模型逐字段注释
2. 参数量速算：嵌入表、注意力投影（含 GQA）、FFN（SwiGLU 的三个矩阵）、MoE 的专家表；一个 7B 级模型的手算示例
3. tie_word_embeddings：输入输出共享一张嵌入表，省了多少、谁在用
4. 显存速算：参数量 × 每权重字节数（FP16 / FP8 / INT4）
5. 每 token 计算量：约 2 × 激活参数量
6. 从 config 推 KV Cache：层数 × KV 头数 × head_dim → 每 token 的字节数
7. 上下文相关字段：max_position_embeddings、rope_theta、滑窗设置
8. 常见坑：同名不同义的字段、base 版与 chat 版的配置差异

## 参考材料

- Shoeybi et al., 2019, Megatron-LM——Transformer 参数量公式的出处
- Hugging Face 的模型配置文档（PretrainedConfig）
- 实物：Llama 3 8B、Qwen3.8、Gemma 4 的 config.json 各一份
