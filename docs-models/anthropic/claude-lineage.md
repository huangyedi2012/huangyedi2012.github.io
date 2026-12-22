---
slug: /anthropic
sidebar_position: 1
title: Anthropic：Claude 系列
description: Claude 系列更新路径：Haiku/Sonnet/Opus 三档制、computer use 首创、Claude 4.5 的 effort 分档到 Opus 5.5 的思考常开与 Fable 顶配线，每次更新补了什么
keywords: [Claude, Opus 4.5, Opus 4.6, Opus 5, Opus 5.5, Fable, computer use, agent teams, adaptive thinking, Anthropic]
---

# Anthropic：Claude 系列

Anthropic 的标签是"安全 + 编码 + 长任务可靠性"。它有两个行业首创：**computer use**（2024-10，模型直接操作屏幕）和 **effort / adaptive thinking**（让用户或模型自己决定想多久）。2026 年起产品线进一步分化：Opus/Sonnet/Haiku 三档之外拆出 **Fable** 顶配研究线，Opus 转向"性价比旗舰"。这条线的主线一句话：**把模型训练成可托付的同事——先想清楚、边做边查、说清楚自己做了什么。**

## 版本演进表

| 版本 | 发布时间 | 上下文 | 关键新增 |
| --- | --- | --- | --- |
| Claude 3 | 2024-03 | 200K | **三档制确立**：Haiku / Sonnet / Opus |
| Claude 3.5 Sonnet | 2024-06 | 200K | 当年性价比标杆；10 月配 **computer use**（行业首创） |
| Claude 3.7 | 2025-02 | 200K | extended thinking：思考预算可调 |
| Claude 4（Opus/Sonnet） | 2025-05 | 200K | 长任务连续编码数小时；Opus 4.1（8 月）小幅升级 |
| Sonnet 4.5 / Haiku 4.5 | 2025-09/10 | 200K/1M beta | Sonnet 4.5 首开 1M beta；agent 长跑能力 |
| **Opus 4.5** | 2025-11-24 | 200K | **effort 参数**（1 模型 3 档）、computer use zoom、thinking 块跨轮保留、价格下调 |
| **Opus 4.6** | 2026-02-05 | **1M beta** | **agent teams**（多 agent 分工协作）、adaptive thinking、context compaction、128K 输出 |
| Opus 4.8 | 2026 年中 | 1M | agentic 能力继续增强（GPT-5.6 发布时仍以其为对标） |
| **Opus 5** | 2026-07-24 | 1M | Opus 档的 step change：编码、agent、专业工作 |
| **Opus 5.5** | 2026-09-22 | **1M 默认** | **思考常开**（不可关闭）、per-message effort、任务预算、中途插系统消息；价格降至 \$4/\$20（-20%），实测任务成本约 -40% |
| Fable 5.1 / 5.2 | 2026 | 1M | **顶配研究线**：最高档智能（\$8/\$40），配最高级别安全防线 |

## 阶段一：三档制与 computer use（2024）

Claude 3 确立了小/中/大三档 SKU，之后成为全行业模板。2024-10 的 computer use 是这条线最重要的赌注：让模型看截图、点鼠标、敲键盘——两年后这成了 GPT-6、Gemini 4 共同的主战场。

## 阶段二：编码与长任务（2025）

Claude 4 系列靠 Claude Code 产品化"连续编码数小时"的能力；4.5 系列（9/10/11 月连发三款）引入 effort 参数——一个模型内用低/中/高切换单位成本，Opus 4.5 在 medium 档即可用 76% 更少的输出 token 达到 Sonnet 4.5 的 SWE-bench 水平。**"让用户选智能浓度"从这时候起成为各家的标准做法。**

## 阶段三：1M 上下文与多 agent（2026 上半年）

Opus 4.6（2026-02-05）是产品层更新最密集的一次发布：

- **1M 上下文**（beta）：首个 Opus 档 1M，配长上下文检索质量的重训；
- **agent teams**：多个 agent 拆分任务、各自负责、直接协调，取代单 agent 串行执行；
- **adaptive thinking**：思考从"开关 + 预算"变成模型自适应决定，手动预算随即弃用；
- **context compaction**：自动压缩旧上下文支持更长的运行。

## 阶段四：性价比旗舰与顶配分化（2026 下半年）

Opus 5.5 把方向反过来：不追绝对性能，而是**把接近顶配的能力做成大家用得起**——思考常开（API 直接拒绝关闭请求）、默认 1M、缓存读 \$0.20（-60%）、输出快 30%，官方口径典型任务成本比 Opus 5 低约 40%。同时行为审计得分历代最佳：更少做不可逆操作、更抗 prompt 注入。绝对性能前沿则交给 Fable 线（5.1 → 5.2），形成"Opus 管性价比、Fable 管天花板"的双线结构。

## 这条线在补什么

1. **可托付性**：先澄清需求再动手（Plan Mode）、自查错误、明说做了什么——把"安全"从拒答训练变成行为质量；
2. **长任务的单位经济学**：effort 分档、压缩、缓存、任务预算，逻辑与 OpenAI 的 5.6 完全同构；
3. **多 agent 组织**：从 subagent 编排到 agent teams，模型从"工人"变成"包工头"。

## 同代位置

Opus 5.5 发布当天与 GPT-6 Sol 正面对撞，双方口径互相引用对方为对标；在 GDPval-AA（知识工作）与 Terminal-Bench（agentic 编码）上两者交替领先。横向对比见[总览](/models/)。

## 原文

- [Introducing Claude Opus 4.5](https://www.anthropic.com/news/claude-opus-4-5)（2025-11-24）
- [Introducing Claude Opus 4.6](https://www.anthropic.com/news/claude-opus-4-6)（2026-02-05）
- [Claude Opus 5](https://www.anthropic.com/news/claude-opus-5)（2026-07-24）
- [Claude Opus 5.5](https://www.anthropic.com/news/claude-opus-5-5) 与 [changelog](https://claude.com/changelog/claude-opus-5-5)（2026-09-22）
- [Claude Platform release notes](https://platform.claude.com/docs/en/release-notes/overview)（各 API 日期与价格）
