---
sidebar_position: 1
title: Agent 概述
description: LLM Agent 的核心循环：规划、记忆、工具、行动
---

# Agent 概述

（示例文章，替换为你的正式内容）

LLM Agent = **LLM 作为大脑** + **工具（Tools）** + **记忆（Memory）** + **规划（Planning）**。

## 核心循环

```
感知输入 → 思考(Reason) → 行动(Act: 调用工具) → 观察(Observe) → 循环
```

即 ReAct（Reasoning + Acting）范式。

## 关键主题

- **Function Calling / Tool Use**：结构化的工具调用协议
- **MCP（Model Context Protocol）**：连接工具与数据源的开放协议
- **上下文工程**：如何在有限上下文窗口内注入最有效的信息
- **多智能体协作**：任务分解与角色分工
