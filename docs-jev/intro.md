---
sidebar_position: 0
slug: /
title: Jev 模型
description: Jev 是什么？TypeSafe AI 的 System One 模型——不生成文本，只对类型化问题返回带校准概率的决策。讲清它和 LLM 的区别、适用边界与生态全貌
keywords: [Jev, System One 模型, TypeSafe AI, 决策模型, RLCD, 校准概率]
---

# Jev 模型

:::note[信息时效]
Jev 迭代很快，本文信息截至 **2026 年 12 月**。版本、价格、限额等请以[官方文档](https://docs.typesafe.ai/models)为准。
:::

## 一句话定义

**Jev** 是 [TypeSafe AI](https://typesafe.ai) 于 2026 年 9 月 15 日发布的模型，官方称之为第一个 **System One 模型**（System One model）。

它**不生成文本，只做判断**：你传入一段待判断的内容（`state`）和若干类型化的问题（`questions`），它针对每个问题返回一个**概率分布**，而不是一段话。

TypeSafe 在[发布文章](https://typesafe.ai/blog/introducing-system-one-models-and-jev)里的比喻是：Jev 是一次"前沿智能的函数调用"——非结构化的 state 进，类型化、带概率的决策出。

## 它解决什么问题

今天让 LLM 在软件里做一个判断（分类、路由、打分、是否放行），标准做法是：写提示词 → 让模型生成一段文本（通常是 JSON）→ 解析 → 校验 → 失败就重试。这条路径有三个固有成本：

1. **慢**：答案再短也要逐 token 生成，还要每次都带上大段系统提示词。
2. **贵**：按输入输出 token 计费，一次判断往往要消耗成百上千个 token。
3. **不牢靠**：格式可能出错；模型嘴上说"置信度 90%"，并不代表它真有九成把握。

Jev 的思路是把这几步合成一步：**候选答案在提问时就由你定死，模型只负责在候选上分配概率**。于是：

- **不会出现格式或类型错误。** 可能的输出是你预先给定的，模型不可能"编"出一个不合法的值。
- **概率是校准的（calibrated）。** 被赋予 0.8 的一批判断，大约 80% 会成真。代码因此可以按阈值决定"自动执行"还是"转人工"。
- **又快又便宜。** 所有答案一次并行算出，没有逐 token 解码。官方口径是多数调用约 100 毫秒完成，只按输入 token 计费。

## 看一个例子

下面是一次真实结构的请求（取自官方 Quick start）：一条工单，同时问三个问题。

```json
{
  "model": "jev-latest",
  "state": "Our API integration started returning 500 errors on every request about 20 minutes ago, and we can't process any customer orders until this is fixed.",
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which team should handle this",
      "criteria": {
        "billing": "Payment or subscription issues",
        "technical": "Bugs or integration problems",
        "sales": "Pricing or account questions"
      }
    },
    "frustration": {
      "type": "score",
      "instructions": "How frustrated the customer appears",
      "criteria": [
        "Calm, just stating facts",
        "Frustrated but civil",
        "Very angry, strong language"
      ]
    },
    "is_urgent": {
      "type": "noul",
      "instructions": "The message conveys urgency or time-sensitivity"
    }
  }
}
```

返回的不是文字，而是三个答案（节选自官方示例，省略了 `legend` 和 `usage` 两个字段）：

```json
{
  "model": "jev-1.14.0",
  "answers": {
    "department": {
      "type": "choice",
      "choice": "technical",
      "confidence": 1.0,
      "probabilities": { "billing": 0.0, "technical": 1.0, "sales": 0.0 }
    },
    "frustration": {
      "type": "score",
      "score": 0.59,
      "confidence": 0.38,
      "probabilities": { "0": 0.41, "1": 0.59, "2": 0.0 }
    },
    "is_urgent": { "type": "noul", "noul": 0.99 }
  }
}
```

读法：该转给技术团队，且非常确定；客户介于"平静"和"不满但克制"之间（`score` 是 0–2 量表上的期望值 0.59，置信度不高）；消息表达出紧急性的概率是 0.99。每个字段的确切含义见[三种原语](./01-usage/primitives.md)。

## 和 LLM 的区别

Jev 不是"更强的 LLM"，也不是"更小的 LLM"，而是另一类模型。它是一个**判别式模型**：做分类和回归，不做生成。

| 维度 | LLM（GPT、Claude 等） | Jev |
| --- | --- | --- |
| 输出 | 字符串，程序使用前要解析、校验 | 类型化的值 + 概率分布，天然合法 |
| 采样方式 | 顺序，逐 token 生成 | 并行，一次查询给出全部答案 |
| 置信度 | 即使被要求给，也倾向过度自信且不一致 | 随每个输出给出校准概率 |
| 擅长 | 开放式生成、多步推理、写代码、写解释 | 高频、有界、答案可预先枚举的判断 |
| 时延 | 前沿模型约 3–329 秒 | 约 70–500 毫秒，多数约 100 毫秒 |
| 计费 | 输入约 \$0.20–\$10 / 百万 token，输出更贵 | 输入 \$0.042 / 百万 token，输出免费 |
| 定制 | 开源模型可自行微调 | 不提供微调，所有账户共用同一套权重 |

表中 LLM 一列的描述与数字是 TypeSafe 发布时给出的对比口径，仅作量级参考；Jev 一列来自[官方文档](https://docs.typesafe.ai/models)。

一个常被忽略的差别是**问题的独立性**：一次请求里的每个问题都只看 `state`，彼此看不到。问"客户是否愤怒"不会影响"该转给哪个队列"的答案，你在代码里怎么组合它们都行。

## 它擅长什么、不擅长什么

分水岭只有一条：**答案空间是否有界、能否预先写出来。**

| 适合交给 Jev | 不适合 |
| --- | --- |
| 工单 / 内容的分类与路由 | 写文章、写代码、写解释 |
| 内容审核、输入输出护栏 | 开放式生成（候选无法预先枚举） |
| 重排序、按量表打分 | 多跳推理、多层间接引用 |
| 给 Agent 的工具调用当"门卫" | 精确算术、计数、日期比较 |
| 对海量"暗数据"逐行打标 | 需要给出理由、可审计解释的场景 |
| 实时循环里的决策（游戏、界面交互） | 一个问题里藏多个判断 |

官方把这些短板列得很直白，见 [Model jaggedness](https://docs.typesafe.ai/model-jaggedness)。核心建议是：**能用代码算的别问模型，一个问题只问一件事。**

:::caution["无幻觉"不等于"不会错"]
Jev 不会输出不合法的值，但它仍然会把概率分错。TypeSafe 发布时自己公布的工作流评测里，Jev 的准确率是 67.8%，低于最强的 LLM（74.1%）——它赢在快约两个数量级、便宜约两个数量级，而不是更准。选它是因为**在大量高频判断上，"够准 + 便宜 + 知道自己什么时候不准"比"最准"更值钱**。
:::

## 生态：官方与开源

Jev 本身是闭源的，只能通过托管 API 使用，权重和训练细节都没有公开。但它发布后的三个月里，社区出现了一批开源的同类模型——Cloudflare 的 **Clef**、**Kev**、**Lev**、**Laya**、**OpenJev**，以及 vLLM-SR 的 **Decision 3.0（[d3](./02-training/open-source/vllm-sr-d3.md)）** 家族等。它们大多实现了与 Jev 相同的接口，把 SDK 的 `base_url` 改一下就能换成自己部署的模型。开源模型的对比、部署命令与选型建议，见[开源复现综述里的「模型怎么选」](./02-training/open-source/overview.md)。

## 接下来读什么

1. [三种原语](./01-usage/primitives.md)——Choice / Score / Noul 到底怎么问、怎么读。
2. [使用模式](./01-usage/patterns.md)——怎么把 Jev 用对，以及怎么和 LLM 配合。
3. [Jev 是怎么训练出来的](./02-training/training-pipeline.md)——RLCD 的原理：从预训练模型到校准的决策分布。
4. [推断的架构：Jev 内部长什么样](./02-training/jev-internals.md)——从 API 黑盒行为反推内部结构：共享 state、隔离分支、读出头与可能的 MoE。
5. [开源复现综述](./02-training/open-source/overview.md)——开源社区的训练方案、Decision Index 榜单与各模型子章节（含官方开源权重的 vLLM-SR d3）。
6. [自我改进循环与研究自动化](./02-training/open-source/rsi-loops.md)——RSI 的谱系、纪律与边界：Karpo 和 RSI-Jev 是怎么"自己超越自己"的。
7. [训练计划：从基座模型训练一个 Decision 模型](./03-project/overview.md)——自己动手的可勾选清单：直接上 RLCD 的八个阶段，从定规模、读出头到 RSI 迭代，配方对齐 Laya / Clef / Karpo。
8. [可下载数据集清单](./03-project/datasets.md)——阶段 2 的弹药库：现成决策格式数据、按题型组织的上游来源、评测资源与禁入黑名单，链接逐一核验，附下载命令。

## 延伸阅读

- [Introducing System One Models & Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)——TypeSafe 发布文章
- [AI primer](https://docs.typesafe.ai/introduction/machine-learning-primer)——官方解释为什么要训练"校准的决策模型"
- [Jev: System One models for Prod, not God](https://latent.space/p/jev)——Latent Space 对创始人 Diogo Almeida 的长篇访谈
- [Jev (AI model)](https://en.wikipedia.org/wiki/Jev_%28AI_model%29)——Wikipedia 词条
