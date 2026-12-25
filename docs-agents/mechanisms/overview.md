---
draft: true
sidebar_position: 1
title: 核心机制综述
description: Agent 的几个核心零件各有一篇深挖——工具调用（Function Calling）、MCP 协议、上下文工程、记忆系统；地图与阅读顺序
keywords: [核心机制, 工具调用, MCP, 上下文工程, 记忆, 综述, 阅读路线]
---

# 核心机制综述

:::note[🚧 占位页 · 规划中 · 分类综述]
本页建议等本分类的文章写完后再写。动笔时删掉顶部的 `draft: true` 和本块；发布时在 `_category_.json` 里补 `"link": {"type": "doc", "id": "mechanisms/overview"}`，侧边栏的分类名才可点击。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)——四个组件的表格。
- **这一组回答**：概述里各给了一段话的四个零件，各自展开成一篇：模型怎么调工具、工具怎么标准化接入、上下文怎么管、记忆怎么存。
- **写作方式**：仿 [后训练综述](/llm-training/fine-tuning/overview)。

## 收录文章（规划中）

1. **工具调用：Function Calling 从 schema 到执行**——一次调用的解剖、schema 设计、工具太多怎么办、错误设计
2. **MCP 协议：Host、Client、Server 与三大原语**——三层架构、原语、传输、鉴权、写一个最小 server
3. **上下文工程：预算、裁剪与压缩**——预算分配、工具结果治理、压缩与外置、子 Agent 隔离
4. **记忆系统：工作记忆、长期记忆与外部存储**——分类、写入、存储、检索、遗忘
