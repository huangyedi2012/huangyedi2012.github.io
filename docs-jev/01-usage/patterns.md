---
sidebar_position: 5
title: 使用模式
description: 怎么把 Jev 用对：代码优先、原子问题、置信度门控，七个官方架构模式，如何与 LLM 配合，以及九种已知短板的应对
keywords: [Jev 使用模式, 置信度路由, 原子问题, speculative fan-out, Jev 与 LLM 配合]
---

# 使用模式

学会调用 Jev 只需五分钟，难的是换一种方式想问题。官方文档直言，即使是 LLM 的老手，也需要练习。这篇讲三件事：Jev 式软件的设计原则、几个经过验证的架构模式，以及和 LLM 怎么分工。

## 心法：代码优先

Jev 是用来构建 **AI 驱动的软件**的，不是用来构建 Agent 的。它不写代码，也不决定自己下一步做什么。它提供的是可以嵌进软件的 AI 原语：**代码始终掌握控制流，模型只负责非结构化数据上的常识判断**。

官方给出的设计原则可以浓缩成五条：

1. 控制流、确定性规则和副作用留在代码里。
2. 把宽泛的判断拆成窄的、类型化的问题，写明确的 `instructions` 和 `criteria`。
3. 每个问题只给它需要的上下文。
4. 用概率和置信度决定：执行、请求确认，还是升级。
5. 独立的问题一起问，然后在代码里组合答案。

### 为什么要拆

**这是整篇指南里最重要的一条。** 一个宽泛的问题把好几个判断藏在一个答案后面，你看不见是哪一步出的错，也没法单独调。拆成原子问题后，每个判断都能被检查、被调整、被组合。

拆解不会带来更多的往返——同一个 `state` 上的问题是并行求值的。

TypeSafe 创始人 Diogo Almeida 在 [Latent Space 播客](https://latent.space/p/jev)里把这件事讲得很直白：过去的做法是把所有指令塞进一条系统消息，指望每一条都被遵守——那相当于一个塞满东西的全局变量。拆解之后，每个小决定都可以单独评测；发现一个没覆盖到的情况，就加一个问题或一个阈值，并把它留作测试用例——这个问题从此永远解决，不会因为上下文腐烂而复发。他的原话是："这就像不用机器学习的机器学习。"

### 能用代码算的，别问模型

```python
days_overdue = (today - invoice.due_date).days

if days_overdue > 30:
    route_to_collections(invoice)
```

这类逻辑确定、免费、可靠。能用普通工作流表达的，就不要用 Agent 的 `while` 循环。

## 七个官方模式

| 模式 | 做什么 | 收益 |
| --- | --- | --- |
| 推测性扇出 | 一次请求问很多问题，包括可能用不上的，由代码决定哪些相关 | 成本、速度 |
| 先用 Noul 筛 | 先问一个便宜的是非题，通过了才跑昂贵的步骤 | 成本、速度 |
| 伴随 Noul | 给 Choice 配一个 Noul 问"有没有合适的选项"，让代码能识别"都不合适" | 可靠性 |
| 按置信度路由 | Score 的置信度低就转人工，其余按分数处理 | 可靠性、安全 |
| 按概率路由 | 风险越高的动作，概率阈值越高 | 可靠性、安全 |
| 复合评分 | 把几个维度合成一个分数 | 成本、可靠性 |
| 折叠重复 | 对每一对条目问"后者是不是前者的副本"，丢掉副本 | 成本、可靠性 |

共同点是：每个模式都把一个决策拆成小的 System One 问题，**决定权留给你的代码**。下面挑最重要的几个展开。

### 先用 Noul 筛，还是一次问完？

如果后面的步骤和筛选问题用的是同一个 `state`，不要拆——全放进一次请求，代码忽略用不上的答案就行。这是推测性扇出。

只有当下一步明显更贵时，先筛才值得多一次往返：

- 下一步需要更大的 `state`（客户记录、完整会话、要另取的附件）；
- 下一步是更慢的模型（一次 LLM 调用）；
- 下一步是人。

筛选本身也要留出"定不下来"的出路。官方的共享邮箱例子里，一条只看消息本身的 Noul 问"发件人是否期待回复"，答案是 0.44——消息报告了问题，却没说要不要回。这种既不明确是、也不明确否的情况，应该有自己的处理规则，而不是硬归到某一边。

### 推测性扇出：多问是免费的

官方 cookbook 里有一个实测：对 GDPR 维基百科文章问 13 个监管简报问题，合并成一次调用比分开调用**便宜 12.2 倍、快 11.8 倍，答案没有变化**。

处理长内容时还有一个技巧：给 `state` 里的每条消息加一个 ID，然后对每个 ID 各问一个问题。`state` 只算一次，你只为问题本身付费。

### 伴随 Noul：Choice 总会选一个

Choice 永远会挑出一个选项，**哪怕没有一个合适**。问"这条消息是关于哪个产品的"，一条和所有产品都无关的消息照样会得到答案，而且可能概率很高——模型回答的是你问的问题，于是它挑最接近的那个。

解法是在同一个请求里再问一个 Noul：这些选项里到底有没有合适的。官方示例的路由规则：

| 伴随 Noul | Choice | 去向 |
| --- | --- | --- |
| 高于 0.7 | 所选选项高于 0.7 | 对应的产品团队 |
| 在 0.3–0.7 之间 | 或 Choice 拿不准 | 综合支持 |
| 低于 0.3 | 忽略 Choice | 普通收件箱 |

### 复合评分：权重放在代码里

不要问"这条创业路演好不好"，而是分别问市场规模、技术可行性、差异化各打几分，再用**你自己的公式**组合。优先级变了，改代码里的一个系数，不用重写提示词。

没有现成公式时，可以把 Jev 输出的概率当作特征，训练一个下游的经典机器学习模型。

### 按不确定性路由

拿不准的答案不要硬用。官方给的起始做法是把概率分成三段：高概率自动执行；中等概率谨慎处理（请用户确认、标记复核、或补充信息）；低概率不执行，转人工或走别的路径。边界画在哪，取决于代价。

## 和 LLM 配合：System One + System Two

Jev 和 LLM 不是竞争关系，它们回答的是不同类型的问题：**决策重复、高频、答案范围事先已知，用 Jev；需要生成文本、代码、书面理由，或一次性的复杂推理，用 LLM。** 实践中两者是互补的。

几种常见的组合方式：

1. **Jev 做护栏。** 对 LLM 的输入、推理轨迹和输出做判断：有没有越狱企图、引用是否被原文支持、回答是否偏题。它便宜到可以对每一条都跑。
2. **Jev 做级联的第一层。** 高置信度的自动处理，低置信度的交给更强的 LLM 或人。校准的概率让这个交接很干净——按阈值路由即可。
3. **Agent 动手之前先判断。** 工具候选太多时，先用 Jev 把候选缩小，再让 LLM 决定。TypeSafe 为编程 Agent 出了专门的指南。
4. **需要抽取自由文本时反过来越过 Jev。** 用正则或生成模型抽出一组候选，让 Jev 从中选正确的那个——它不擅长生成，但很擅长挑选。

关于边界，Latent Space 主持人 swyx 分享过他的实测：**单跳判断上 Jev 的表现是顶尖的，多跳推理则会随着跳数增加而单调变差。** 需要多跳推理的部分，交给 System Two，或者拆成多次请求、在代码里串联。

## 完整示例：工单分诊

下面是官方 `triage_ticket.py` 的精简版，把前面几条原则串了起来：确定性状态直接返回、只发送相关的结构化上下文、一次并行问六个原子问题、用代码里的权重组合、按不确定性路由。

```python
from typesafe_sdk import Choice, Noul, NoulCriteria, Score, TypeSafeClient


def triage_ticket(ticket, customer):
    # 1. 能用代码处理的，不问模型
    if ticket["status"] == "closed":
        return "no_action"

    open_orders = [o for o in customer["orders"] if o["status"] != "delivered"]

    # 2. 只放进问题需要的结构化上下文
    state = {
        "ticket": {"message": ticket["message"], "sender": ticket["sender"]},
        "customer": {"plan": customer["plan"], "open_orders": open_orders},
    }

    # 3. 把宽泛的判断拆成原子问题，一次并行问完
    questions = {
        "topic": Choice(
            instructions={
                "question": "Which team should handle `ticket.message`?",
                "focus": "Classify the customer's primary request.",
            },
            criteria={
                "billing": {
                    "what": "Charges, invoices, refunds, or subscriptions",
                    "not_for": "Order tracking or account access",
                    "examples": ["I was charged twice", "Where is my refund?"],
                },
                "orders": {
                    "what": "Order status, delivery, cancellation, or returns",
                    "not_for": "Charges or account access",
                    "examples": ["Where is my order?", "Cancel my shipment"],
                },
                "account": {
                    "what": "Login, profile, permissions, or security",
                    "not_for": "Charges or order tracking",
                    "examples": ["Reset my password", "I cannot sign in"],
                },
            },
        ),
        "requests_credentials": Noul(
            instructions={
                "question": "Does the message request a sensitive credential?",
                "inspect": "`ticket.message`",
                "focus": "Look for a request to disclose the credential itself.",
            },
            criteria=NoulCriteria(
                true={
                    "what": "Asks the recipient to disclose a credential",
                    "examples": ["Reply with your password", "Send us your API key"],
                },
                false={
                    "what": "Does not ask the recipient to disclose a credential",
                    "not_for": "A legitimate instruction to reset a credential",
                    "examples": ["Use this link to reset your password"],
                },
            ),
        ),
        "sender_identity_mismatch": Noul(
            instructions={
                "question": "Does the claimed sender identity conflict with its domain?",
                "compare": ["`ticket.sender.display_name`", "`ticket.sender.email`"],
            },
        ),
        "unexpected_reward": Noul(
            instructions={
                "question": "Does the message announce an unexpected reward?",
                "inspect": "`ticket.message`",
            },
        ),
        "refund_requested": Noul(
            instructions="Does the customer explicitly request a refund or credit?",
        ),
        "frustration": Score(
            instructions="How frustrated does the customer appear?",
            criteria=[
                "Calm and matter-of-fact",
                "Frustrated but civil",
                "Very angry or threatening to leave",
            ],
        ),
    }

    with TypeSafeClient() as client:
        response = client.system_one(state=state, questions=questions)

    # 4. 用自己定的权重组合独立信号
    answers = response.answers
    spam_risk = (
        0.45 * answers["requests_credentials"].noul
        + 0.30 * answers["sender_identity_mismatch"].noul
        + 0.25 * answers["unexpected_reward"].noul
    )

    # 5. 按不确定性路由：拿不准就升级
    spam_is_uncertain = 0.4 < spam_risk < 0.6
    if spam_is_uncertain or answers["topic"].confidence < 0.75:
        return route_to_human_review(ticket)
    if spam_risk >= 0.6:
        return quarantine_as_spam(ticket)

    if answers["topic"].choice == "billing":
        return route_to_billing(
            ticket, refund_requested=answers["refund_requested"].noul >= 0.7
        )
    if answers["topic"].choice == "orders":
        return route_to_orders(ticket)

    priority = (
        "high"
        if answers["frustration"].confidence >= 0.7 and answers["frustration"].score >= 1.5
        else "normal"
    )
    return route_to_account_support(ticket, priority=priority)
```

注意 `refund_requested` 这个问题是"投机性"的：只有话题是 `billing` 时才会用到。但因为它和别的问题并行求值，多问它几乎不花代价，比分两次请求划算。

## 已知短板与应对

官方在 [Model jaggedness](https://docs.typesafe.ai/model-jaggedness) 里列了九种已知的失败模式，以及各自的替代做法：

| 失败模式 | 怎么办 |
| --- | --- |
| 字面理解：回答你写下的问题，不是你心里想的那个 | 写出确切的条件，把边界情况放进 `criteria` |
| 数学与数字：不是计算器，计数不可靠，数值表征不如语义表征 | 算术留在代码里 |
| 日期时间比较：把日期当文本读，不是有序的量 | 抽取交给模型，比较放在代码里 |
| 间接引用：双重否定、"属性的属性"、多跳推理都会掉准确率 | 写直接的指令，指名相关的 `state` 部分 |
| 大量无关细节的 `state` | 先在代码里检索、过滤 |
| 对抗性内容：`state` 里的注入指令可以移动答案 | `criteria` 写明确，部署前测边界情况 |
| `instructions` 与 `criteria` 矛盾 | 把两者对齐 |
| Choice 选项顺序 | 打乱顺序复核 |
| 生成：没受过生成文本的训练 | 换生成模型 |

关于计数，官方给了一个漂亮的示范：**不要问"有几个水果"，而是在代码里遍历，每个条目问一个 Noul，再自己加总。**

```python
items = ["typesafe", "apple", "california", "banana", "likes", "calibration", "orange", "vertex"]

result = client.system_one(
    {"items": items},
    {
        f"item_{i}": Noul(instructions=f"Is `items[{i}]` the name of a fruit?")
        for i in range(len(items))
    },
)

count = sum(result.nouls[f"item_{i}"].noul > 0.5 for i in range(len(items)))
```

官方在页尾反复强调的四条"别这么做"：问代码能精确计算的事；一个问题里藏多个判断；System Two 式的多层间接；给 `state` 塞比问题需要更多的上下文。

## 版本与稳定性

- **Jev 不是严格确定性的。** API 没有种子或温度参数。它被设计为对相同输入返回稳定的答案，但并非逐位一致。官方的 self-consistency cookbook 实测：对一条声明重复提问，最不稳定的那个决策平均 **3.8%** 的重复会发生变化。所以别把阈值贴着几个测试用例来调。
- **钉住版本号。** `jev-latest` 是会移动的别名。按某个版本调好的概率阈值，换版本前要在自己的数据上重新评估——官方在每次发布的 changelog 里都这么提醒。
- **校准是针对一群预测而言的。** "0.8 的判断约 80% 成真"描述的是一个群体，不是任何单个答案的保证。

## 延伸阅读

- [How to build with System One](https://docs.typesafe.ai/concepts/how-to-build-with-system-one)——官方设计指南，本文多数原则出自这里
- [Patterns](https://docs.typesafe.ai/patterns)——七个架构模式的完整版与可运行的 Playground 示例
- [Model jaggedness](https://docs.typesafe.ai/model-jaggedness)——已知短板清单
- [Parallel questions cookbook](https://docs.typesafe.ai/cookbooks/parallel_questions)、[Self-consistency cookbook](https://docs.typesafe.ai/cookbooks/consistency_noul_cookbook)
- 中文实践：[datawhalechina/jev-cookbook](https://github.com/datawhalechina/jev-cookbook)，含 18 篇官方实战配方的逐篇复刻
- 下一步：[Jev 是怎么训练出来的](../02-training/training-pipeline.md)
