---
draft: true
sidebar_position: 2
title: Agent 安全：提示注入与权限边界
description: 会调工具的模型把提示注入从"说错话"升级为"做错事"——直接与间接提示注入的原理、攻击面（网页、邮件、文档、工具返回值）、为什么很难在模型侧根治；设计层面的防线：动作与数据分离、权限最小化、不可信内容隔离、高危动作人工确认、沙箱与审计，以及 OWASP 清单的对应
keywords: [Agent 安全, 提示注入, prompt injection, 间接提示注入, 权限, 最小权限, 沙箱, OWASP LLM Top 10, 过度代理, 数据外泄, guardrails, 护栏, CaMeL, 审计]
---

# Agent 安全：提示注入与权限边界

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)；「核心机制」的《工具调用》；「设计模式」的《人机协作》（规划中）。
- **要回答的问题**：一封邮件怎么让 Agent 把通讯录发出去？为什么让模型"忽略恶意指令"的提示词不管用？哪些防护必须放在模型之外？
- **与站内其他文章的分工**：审批与权限分级的产品设计见《人机协作》（规划中）；第三方 MCP server 的信任边界见《MCP 协议》（规划中）。本篇讲威胁模型与防护体系。

## 大纲（建议）

1. 威胁升级：从生成有害文本到执行有害动作
2. 提示注入的类型：直接注入与间接注入（藏在 Agent 读到的内容里）；经典案例
3. 为什么难根治：指令与数据是同一个 token 序列
4. 防线一，设计层隔离：动作通道与数据通道分离、双模型分工、不可信内容的标记
5. 防线二，权限最小化：默认只读、按任务授权、短期凭证、限定作用域的工具
6. 防线三，执行层：沙箱、网络白名单、高危动作人工确认、速率与金额上限
7. 防线四，检测：输入输出扫描、异常行为监测、审计日志
8. 标准清单：OWASP LLM Top 10 与 Agentic AI 安全清单的对应
9. 速查表

## 参考材料

- Greshake et al., 2023, Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection
- Debenedetti et al., 2025, Design Patterns for Securing LLM Agents against Prompt Injections；CaMeL: Defeating Prompt Injections by Design
- OWASP Top 10 for LLM Applications；OWASP 的 Agentic AI 安全清单
