---
draft: true
sidebar_position: 3
title: 约束解码与结构化输出：JSON、语法与工具调用
description: 让输出保证合法——logits processor 怎么在每步屏蔽不合法 token、从 JSON Schema 编译到语法 / 状态机（GBNF、xgrammar、Outlines）、"合法 JSON"与"符合 schema"的保证程度、函数调用参数为什么必合 schema、约束对生成质量与速度的影响，以及它与投机解码的冲突
keywords: [约束解码, constrained decoding, 结构化输出, structured output, JSON mode, JSON Schema, logits processor, 语法约束, grammar, GBNF, xgrammar, Outlines, function calling, logit bias, 状态机]
---

# 约束解码与结构化输出：JSON、语法与工具调用

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[解码策略](../decoding.md)——温度、截断、重复惩罚都是 logits processor。
- **要回答的问题**："保证输出合法 JSON"靠提示词还是靠解码器？状态机怎么从 schema 编译出来？约束会不会逼模型说出更差的内容？为什么它和投机解码一起用会掉速？
- **与站内其他文章的分工**：Agent 怎么使用工具调用，见「Agent 开发」专题的《工具调用》（规划中）。本篇讲解码器内部的机制。

## 大纲（建议）

1. logits processor：解码策略与约束在同一层实现
2. token mask：每步把不合法 token 的 logits 置为负无穷
3. 语法从哪来：正则 / 上下文无关文法 / JSON Schema → 状态机；token 与字符的对齐问题（一个 token 可能横跨合法与非法）
4. 工具：llama.cpp 的 GBNF、Outlines、xgrammar、TensorRT-LLM 的结构化输出
5. 保证的层级：合法 JSON → 符合 schema → 语义正确；前两层靠约束，第三层靠不了
6. 副作用：强制路径上的概率失真、预填充回复（prefill reply）技巧、对延迟的影响
7. 约束下的采样：温度与 top-p 还起作用吗
8. 与投机解码的冲突：草稿 token 常被 mask 否决，接受率下降
9. 速查表

## 参考材料

- Willard & Louf, 2023, Efficient Guided Generation for Large Language Models（Outlines）
- llama.cpp 的 GBNF 语法文档；xgrammar 项目说明
- OpenAI、Anthropic 的 Structured Outputs 文档；vLLM 结构化输出文档
