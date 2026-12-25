---
draft: true
sidebar_position: 3
title: MCP 协议：Host、Client、Server 与三大原语
description: Model Context Protocol 把"给模型接工具"标准化——host / client / server 三层架构，tools / resources / prompts 三类服务端原语与 sampling / elicitation 等客户端能力，stdio 与 Streamable HTTP 两种传输，能力协商与生命周期、鉴权；怎么写一个最小的 MCP server，MCP 解决了什么、没解决什么，以及它与 A2A 等 Agent 间协议的关系
keywords: [MCP, Model Context Protocol, MCP server, MCP client, host, tools, resources, prompts, sampling, elicitation, stdio, Streamable HTTP, A2A, Agent 协议, 工具生态, 鉴权]
---

# MCP 协议：Host、Client、Server 与三大原语

:::note[🚧 占位页 · 规划中 · P0]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：同分类的《工具调用：Function Calling 从 schema 到执行》（规划中）。
- **要回答的问题**：MCP server 和"写个函数注册进去"有什么区别？tool、resource、prompt 三种原语各自适合什么？stdio 和 HTTP 传输怎么选？鉴权与信任边界在哪？有了 MCP 还缺什么？
- **与站内其他文章的分工**：单个工具怎么设计见《工具调用》（规划中）；第三方工具带来的安全问题是「工程落地」的《Agent 安全》（规划中）。本篇讲协议本身。协议迭代快，成文时在开头加"信息时效"说明（参考 [Jev 模型](/jev/) 首页的做法）。

## 大纲（建议）

1. 问题：工具方与 Agent 框架的 M × N 接入碎片化 → 一个开放协议
2. 架构：host（Agent 应用）、client（一对一连接器）、server（工具 / 数据方）
3. 服务端原语：tools（模型可调用）、resources（应用读取的上下文）、prompts（用户触发的模板）——控制权各归谁
4. 客户端能力：sampling（server 反过来请 host 调模型）、elicitation（向用户要输入）
5. 传输：stdio（本地进程）与 Streamable HTTP（远程）；断连恢复
6. 生命周期与能力协商：初始化、capabilities 列表
7. 鉴权与安全：OAuth、信任边界、第三方 server 的风险
8. 动手：写一个最小 server；用 Inspector 调试
9. 生态与局限：MCP 管工具接入，不管 Agent 之间协作——A2A 等协议的位置
10. 速查表

## 参考材料

- MCP 官方规范（modelcontextprotocol.io）与各语言 SDK 文档
- Anthropic 关于 MCP 的发布文章（2024）
- A2A 协议说明（2025）
