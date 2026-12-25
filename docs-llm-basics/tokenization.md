---
draft: true
sidebar_position: 1.5
title: 分词与嵌入：模型的输入端与输出端
description: 文本怎么变成 token、token 怎么变成向量——BPE 的合并过程与词表大小的取舍、字节回退与特殊 token、嵌入查表与 tied embeddings，LM head 怎么把向量变回词表上的概率；顺带讲清语言建模的链式分解与困惑度
keywords: [分词, tokenizer, BPE, 字节对编码, byte-level BPE, SentencePiece, 词表, 特殊 token, chat template, embedding, 词嵌入, tied embeddings, LM head, unembedding, 困惑度, perplexity, 语言建模]
---

# 分词与嵌入：模型的输入端与输出端

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：无硬性前置；先读或后读 [Transformer 架构](./transformer.md) 都行——本篇是把那篇流水线的首尾两段放大。
- **要回答的问题**：一段文字进模型前经历了什么？同一句话在中文、英文、代码里 token 数为什么差好几倍？模型为什么数不清字母、算不准算术？输出端怎么从一个向量得到"下一个词的概率"？
- **与站内其他文章的分工**：分词器对数据与训练成本的影响见 [预训练](/llm-training/pretraining)；交叉熵的机制见 [交叉熵与 KL 散度](/llm-training/loss-functions/cross-entropy)。本篇只讲模型两端这两个零件，以及把它们接起来的语言建模目标。

## 大纲（建议）

1. 为什么不做字符级也不做词级：词表爆炸与序列过长的两难
2. BPE：从字符出发反复合并最高频的相邻对；字节级 BPE 如何消灭 OOV；SentencePiece / Unigram 一句话带过
3. 词表大小的取舍：大词表压缩率好、嵌入表更胖；中英文与代码的压缩率对比（同一句话数 token）
4. 特殊 token 与 chat 模板：BOS / EOS、角色标记、填充；模板不一致为什么会毁掉一次微调
5. 切分如何影响能力：数字逐位切分、代码缩进、拼写与计数类任务
6. 嵌入：one-hot 查表得到向量；隐藏维度；嵌入矩阵与 LM head 的形状
7. 输出端：final norm → LM head → logits → softmax；tied embeddings 为什么对小模型友好
8. 接起来：语言建模的链式分解；困惑度与交叉熵只差一个指数
9. 名词速查

## 参考材料

- Sennrich et al., 2016, Neural Machine Translation of Rare Words with Subword Units——BPE 引入 NLP
- Kudo & Richardson, 2018, SentencePiece: A simple and language independent subword tokenizer
- Radford et al., 2019, Language Models are Unsupervised Multitask Learners（GPT-2，byte-level BPE）
- Press & Wolf, 2017, Using the Output Embedding to Improve Language Models（tied embeddings）
- Singh & Strouse, 2024, Tokenization Counts: The impact of tokenization on arithmetic
- 实物：Llama 3、Qwen 的 tokenizer.json 与词表大小对比
