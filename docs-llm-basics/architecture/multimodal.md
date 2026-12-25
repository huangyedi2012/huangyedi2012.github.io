---
draft: true
sidebar_position: 4
title: 多模态 LLM：图像怎么变成 token
description: 给语言模型装上眼睛的两条路线——外挂式（视觉编码器 + 连接器，LLaVA / Flamingo）与原生式（从预训练起就联合训练的 early fusion）；ViT 把图切成 patch、连接器把视觉特征对齐到词嵌入空间、图像 token 数与分辨率和上下文预算的关系，以及音频、视频、GUI 截图输入的延伸
keywords: [多模态, multimodal, VLM, 视觉语言模型, ViT, patch, 视觉编码器, connector, 连接器, LLaVA, Flamingo, early fusion, 原生多模态, 图像 token, 分辨率, OCR, 视频理解]
---

# 多模态 LLM：图像怎么变成 token

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Transformer 架构](../transformer.md)；同专题的《分词与嵌入》（规划中）——本篇可以看成"图像的分词"。
- **要回答的问题**：一张图进了模型变成多少个 token？为什么高分辨率要切图？"外挂视觉塔"与"原生多模态"差在哪、为什么主流在转向原生？为什么模型看得懂图却读不清小字？
- **与站内其他文章的分工**：各家的落地见 [Gemma 4 31B](/models/gemma-4-31b)（视觉 token 走同一条序列）与 [Qwen3.8](/models/qwen3-8-27b)（原生视觉塔）；跨厂商趋势见[基座模型总览](/models/)。Agent 用截图操作电脑是「Agent 开发」专题的《Computer Use》（规划中）。本篇讲两种路线的通用原理。

## 大纲（建议）

1. 问题：词嵌入是查表，图像没有词表——要把像素变成连续向量
2. 视觉编码器：ViT 把图切成 patch 当成一个短序列做注意力；CLIP 式图文对比预训练
3. 外挂式：编码器 → 连接器（线性投影 / Q-Former / MLP）→ 语言模型；Flamingo 的交叉注意力
4. 原生式：early fusion——图像 patch 与文本 token 从预训练起就在同一序列里；为什么更统一、也更贵
5. 分辨率与 token 预算：动态切图、原生分辨率、一张高清图几千 token 的账
6. 其他模态：音频（离散 token 与连续特征）、视频（时间维压缩）、GUI 截图（与 accessibility tree 的取舍）
7. 能力与短板：细粒度文字识别、计数、空间定位
8. 术语速查

## 参考材料

- Dosovitskiy et al., 2020, An Image is Worth 16x16 Words（ViT）；Radford et al., 2021, CLIP
- Alayrac et al., 2022, Flamingo；Li et al., 2023, BLIP-2；Liu et al., 2023, LLaVA
- Bai et al., 2023, Qwen-VL；Chameleon（2024）——early fusion 的早期探索
- 站内：[Gemma 4 31B](/models/gemma-4-31b) 的"原生多模态"一节
