---
draft: true
sidebar_position: 4
title: Computer Use：GUI 操作与混合工具
description: 让 Agent 直接操作屏幕——截图到动作（点击、输入、滚动、快捷键）的循环、坐标表示与分辨率、accessibility tree 作为补充、虚拟显示器与沙箱、速度慢与错误累积、"截图 + 工具"混合路线的取舍、多 Agent 协作的 computer use，以及 OSWorld 类评测与现状
keywords: [Computer Use, computer use, GUI Agent, 截图, accessibility tree, 操作系统 Agent, OSWorld, CUA, 虚拟桌面, 混合工具, Set-of-Mark, 多模态, 桌面 Agent]
---

# Computer Use：GUI 操作与混合工具

:::note[🚧 占位页 · 规划中 · P1]
正文待写，下面是规划稿。动笔时删掉顶部的 `draft: true` 和本块，按「定位」与「大纲」展开；文中若要链接其他规划中的篇目，须确认对方已发布（否则构建会报坏链）。
:::

## 定位

- **前置**：[Agent 概述](../overview.md)；「核心机制」的《工具调用》《MCP 协议》；「LLM 基础」专题的《多模态 LLM》（规划中）。
- **要回答的问题**：模型怎么知道该点哪里？纯截图与"截图 + 无障碍树 / API 工具"哪个更好？为什么长任务的成功率下降很快？
- **与站内其他文章的分工**：视觉输入怎么变成 token 见「LLM 基础」专题的《多模态 LLM》（规划中）；训练侧（大规模 RL 与虚拟环境）见《训练 Agent 模型》（规划中）。本篇讲系统与产品形态。

## 大纲（建议）

1. 形态：从浏览器操作到桌面 / 全系统操作；产品化的 computer use
2. 循环：截图（或无障碍树）→ 模型决策 → 动作（坐标 / 元素 ID / 键鼠）→ 新截图
3. 表示：像素坐标与缩放、Set-of-Mark 标注、accessibility tree 的优缺点
4. 混合路线：能调 API / MCP 工具时优先调用、GUI 兜底；模型"愿不愿意用工具"的问题
5. 基础设施：虚拟显示器、容器、录屏与回放、动作校验
6. 难点：速度慢、错误累积、长任务的规划；多 Agent 的分解与并行
7. 安全：权限、确认、隔离环境
8. 评测：OSWorld、Online-Mind2Web 等基准；与人类水平的差距
9. 速查表

## 参考材料

- Anthropic 关于 computer use 的发布与文档（2024）；OpenAI Operator / CUA（2025）
- Xie et al., 2024, OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments
- Qin et al., 2025, UI-TARS；COMPUTERRL（ICLR 2026）
- Multi-Agent Computer Use（2026）；Screenshots or Tools?（2026）
