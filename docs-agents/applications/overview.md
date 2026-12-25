---
draft: true
sidebar_position: 1
title: 应用专题综述
description: 落地最多的几类 Agent 形态——知识增强（RAG）、编程 Agent、Computer Use、Deep Research；各自的任务形态、核心工具、评测基准与成熟度
keywords: [应用专题, RAG, 编程 Agent, Computer Use, Deep Research, 综述, 阅读路线]
---

# 应用专题综述

:::note[🚧 占位页 · 规划中 · 分类综述]
本页建议等本分类的文章写完后再写。动笔时删掉顶部的 `draft: true` 和本块；发布时在 `_category_.json` 里补 `"link": {"type": "doc", "id": "applications/overview"}`，侧边栏的分类名才可点击。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)；「核心机制」「设计模式」两个分类。
- **这一组回答**：把前面的零件和模式落到四类已经跑通或正在跑通的形态上。选这四类的标准是：有真实用户、有公开评测、各有代表性（检索、代码、图形界面、长链条研究）。
- **写作方式**：一张"形态 → 核心工具 → 反馈信号 → 代表基准 → 成熟度"对照表。

## 收录文章（规划中）

1. **RAG 与检索：分块、混合检索、重排与 Agentic RAG**——最成熟、最普遍
2. **编程 Agent：harness、工具与反馈循环**——反馈最硬、落地最深
3. **Computer Use：GUI 操作与混合工具**——上限最高、成熟度最低
4. **Deep Research：多轮搜索、并行子 Agent 与引用**——长链条任务的代表
