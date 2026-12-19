---
sidebar_position: 4
title: 三种原语
description: Jev 的 Choice、Score、Noul（以及实验性的 Box）怎么问、怎么读：state 的写法、criteria 的组织、置信度公式与阈值该设在哪
keywords: [Jev 原语, Choice, Score, Noul, confidence, 校准概率, System One]
---

# 三种原语

Jev 只能回答四种类型的问题，官方称之为**原语**（primitives）：**Choice**、**Score**、**Noul**，以及实验性的 **Box**。

每次请求的结构永远是同一个：一个 `state`（要判断的内容）加上若干 `questions`（你想知道的事）。所有问题看到的是同一个 `state`，彼此独立、并行求值，可以在一次请求里随意混用。

## State：要判断的内容

`state` 可以是一个字符串、一个 JSON 对象或一个数组，也可以带图片。官方建议**大多数请求都用对象**，这样每一部分都有名字，关系也清楚：

| 形态 | 适合 | 示例 |
| --- | --- | --- |
| 字符串 | 一条消息、一段文字 | `"My card was charged twice."` |
| 对象 | 有名字的字段、相关记录、应用状态 | `{"message": "My card was charged twice.", "order_id": "A-104"}` |
| 数组 | 一串消息或记录 | `["Hi", "My customer number is TS1337.", "My card was charged twice."]` |

一个对象里可以同时放对话、订单和政策——只要这个判断需要比较这几部分，就该把它们放在一起：

```json
{
  "ticket": {
    "subject": "Duplicate charge",
    "messages": [
      { "from": "customer", "text": "I was charged twice for order A-104. Please refund the duplicate." },
      { "from": "support", "text": "We are checking the charges." }
    ]
  },
  "order": {
    "id": "A-104",
    "charges": [
      { "amount_usd": 49, "status": "captured" },
      { "amount_usd": 49, "status": "captured" }
    ]
  },
  "refund_policy": "Duplicate charges are eligible for a refund."
}
```

两条原则：

- **内容和问题分开。** `state` 放事实材料（工单、订单、政策），`questions` 定义要做的判断。不要把大段背景塞进问题里。
- **只放相关的内容。** 无关的细节是干扰项，会拉低准确率，也让出错时更难定位。先在代码里检索、过滤，再发给模型。

问题里可以用**反引号路径**指向 `state` 里的具体值，例如 `` Does `ticket.messages[0].text` request a refund? ``。这比让模型自己猜"哪段文字"要稳得多。

## Choice：从选项里选一个

答案是一组离散类别中的一个，类别之间没有先后顺序——路由到哪个团队、属于哪个主题、是不是垃圾邮件里的哪一种。

```json
"department": {
  "type": "choice",
  "instructions": "Which team should handle this",
  "criteria": {
    "billing": "Payment or subscription issues",
    "technical": "Bugs or integration problems",
    "sales": "Pricing or account questions"
  }
}
```

`criteria` 是一个"选项名 → 描述"的对象。描述可以是字符串、对象、数组，或者 `null`（选项名本身已经够清楚时）。一个 Choice 最多 255 个选项，每个选项只多花几个 token，所以**把完整的列表给模型**，而不是只给一个缩水的候选集；如果列表可能覆盖不全，加一个 `other` 或 `none of the above`。

返回三个字段：`choice`（概率最高的选项）、`probabilities`（每个选项的概率）、`confidence`。

:::warning[选项顺序会影响答案]
官方观察到 Jev 有时偏向排在最前面的选项。上线前把选项打乱顺序再问一遍，确认答案稳定。
:::

## Score：按量表打分

答案是有序量表上的一个位置——严重程度、愤怒程度、相关度。

```json
"frustration": {
  "type": "score",
  "instructions": "How frustrated the customer appears",
  "criteria": [
    "Calm, just stating facts",
    "Frustrated but civil",
    "Very angry, strong language"
  ]
}
```

`criteria` 是一个**有序数组**，从低到高，至少两级、最多十级。没有 `min` / `max` 之类的数值字段——量表是用文字描述定义的。

返回 `score`、`probabilities`、`confidence` 和 `legend`。其中 `score` 是各等级编号的概率加权平均。比如三级量表上概率是 `(0, 0.52, 0.48)`，那么：

```text
score = 0 × 0.00 + 1 × 0.52 + 2 × 0.48 = 1.48
```

读 `score` 时记住三点：

- 它是一个**位置**，不是数量。1.48 不表示"48% 的客户没有变通办法"。可以用来排序，需要离散结果时就四舍五入到最近的等级。
- 不同的分布可以给出相同的分数。全在等级 1 是 1.0，等级 0 和 2 各一半也是 1.0。所以要把 `probabilities` 和 `confidence` 一起读。
- 置信度低通常意味着三件事之一：等级之间有重叠、这个问题同时在量好几件事、或者 `state` 里的信息不足以定位。

### 怎么写等级

这是用 Score 最容易踩坑的地方，官方文档给的建议很具体：

1. **描述情境，不要描述程度。** "Broken or degraded feature, but workaround exists" 给了模型可以对照的东西；"Moderately severe" 什么都没给。
2. **每个等级是单独评估的。** 模型看不到等级的编号，也看不到相邻等级，所以"比上一级更严重"对它毫无意义。等级只写数字效果很差：把三级写成 `["0", "1", "2"]`，一个"按钮错位几个像素"的报告会得到 `score 0.55, confidence 0.33`；换成三段情境描述，同一个报告得到 `score 0.0, confidence 1.0`。
3. **一个 Score 只量一个维度。** "准时、聪明、有经验"是三件事，一个候选人在其中一项高、另一项低时就无处安放。拆成三个 Score，在代码里组合。
4. **顶端有需要区别对待的极端情况，就单列一级。** 情感量表的顶端如果加上"辱骂或威胁"，才能把这类消息和"非常愤怒"区分开。
5. **答案是没有中间态的离散类别时，用 Choice。**

另外，不要指望用 `score` 在两级之间插值出精确数字。官方直言 Score 的等级在数值校准上偏弱，用它排序、过阈值可以，反推原始数值不行。

## Noul：是非判断

"Noul" 这个名字取自 **Bernoulli**（伯努利）——它问的是一个布尔命题成立的概率。

```json
"is_urgent": {
  "type": "noul",
  "instructions": "The message conveys urgency or time-sensitivity"
}
```

返回只有一个字段 `noul`：陈述为**真**的概率，0 到 1。它没有单独的置信度，因为分布只有"真 / 假"两个结果，这一个数已经说完了全部：接近 1 是明确的"是"，接近 0 是明确的"否"，接近 0.5 就是模型在说"我不确定"。

官方文档记录了 `jev-1.14.0` 对"客户是否要求转人工"这个问题的真实回答：

| 客户消息 | `noul` |
| --- | --- |
| Thanks, that fixed it! | 0.03 |
| How do I reset my password? | 0.06 |
| I need this sorted today, whatever it takes. | 0.26 |
| Are you a bot? | 0.37 |
| Is there any way to speak to someone about my invoice? | 0.83 |
| I have asked three times now. Can I please just talk to a real person? | 0.98 |

第三行很急，但从来没要求找人工；第四行暗示了想要人工，却没有明说。这类消息正是需要靠阈值在代码里做决定的地方。

### 怎么读

一个好的起点是 **0.7 算"是"，0.3 算"否"**，中间地带不要硬凑到某一边，而是给它单独的出路（比如转人工）。阈值往哪边调，取决于错的代价：误报代价高（半夜呼叫值班、发起退款）就调高；漏报代价高（没拦住安全问题）就调低。

### 怎么写

- **一个问题只问一个判断。** "客户是否愤怒**并且**要求退款"是两件事，拆成两个 Noul。
- **让高值表示"是"。** "Does the message contain personal data?" 很清楚；"Is the message free of personal data?" 会把后面读这个值的代码带反。
- **陈述句也可以。** "The customer is requesting a refund" 同样有效，两种写法都在自己的数据上试试。
- **边界微妙时，用 `criteria` 分别描述 `true` 和 `false`** 算什么。

:::note[Noul 不是程度]
"这位候选人 Python 强吗？"得到的 0.5，可能表示"中等水平"，也可能表示"看不出来"——它衡量的是"强"这个命题成立的概率，不是熟练程度。要量程度，用 Score：同样的四位候选人，用四级 Score（无经验 / 了解一些 / 工作中常用 / 深度专家）得到的是 0.0、1.0、2.05、2.89，每个人都落在明确的等级附近。
:::

## Box：在图里找东西（实验性）

Box 回答"目标在图片的什么位置"，返回一个包围盒，四条边都是相对图片尺寸的比例：

```json
"mug": { "type": "box", "instructions": "the coffee mug in `photo`" }
```

需要 Jev 1.14 或更高版本，并且请求要带 `TypeSafe-Danger-Zone-Images: true` 这个头。官方给它的标签是 "Dreamer-ready"：适合做原型，格式和限制都可能变。使用上有两个要点：Box **总会**返回一个框，所以要配一个 Noul 来问目标是否存在；在大图里找小目标要先裁剪，否则容易漏。

## 问题之间是独立的

这是 Jev 最容易被低估的一条性质：**一次请求里的每个问题只看 `state`，看不到别的问题**，答案也不会互相影响。问"客户是否愤怒"不会改变"该转给哪个队列"的结果，两者在统计上相关也没关系。

由此推出两件事：

- 如果后一个问题真的需要前一个问题的答案，就得再发一次请求。共享上下文并不能消除工作流里的逻辑依赖。
- **多问几乎是免费的。** 问题并行求值，加问题几乎不改变响应时间，只多花问题本身的那点 token。所以对一个 `state` 把能问的都问上，然后在代码里决定用哪些。

## 置信度是怎么算的

`confidence` 不是模型额外学出来的"我有多大概率答对"，而是**从概率分布算出来的一个统计量**：全部概率集中在一个结果上就是 1，完全均匀就是 0。它衡量的是答案有多"一边倒"。

Choice（`n` 个选项，`p_max` 是最高概率）：

```text
confidence = (p_max − 1/n) / (1 − 1/n)
```

三个选项、最高概率 0.8 时，置信度是 0.7。只有最高的那个概率参与计算，所以 `(0.6, 0.3, 0.1)` 和 `(0.6, 0.2, 0.2)` 的置信度都是 0.4。

Score（`n` 个等级，`p_i` 是第 `i` 级的概率，`m` 是最可能的等级）。因为等级是有序的，它还会计入概率离峰值有多远：

```text
spread     = Σ p_i × |i − m|
MAD_unif   = (1/n) × Σ |i − (n − 1) / 2|
confidence = max(0, 1 − spread / MAD_unif)
```

三级量表上，`(0, 0.5, 0.5)` 的置信度是 0.25（在相邻两级之间摇摆），而 `(0.5, 0, 0.5)` 是 0（在两端之间撕裂）。同样的分布用 Choice 公式算都是 0.25，看不出区别。

Noul 没有置信度。如果需要和 Choice 放在同一尺度上比较，可以用它离 0.5 的距离：`|2p − 1|`。

### 阈值该设在哪

官方的建议很明确——先想清楚你的代码要知道什么：

| 问题类型 | 对什么设阈值 |
| --- | --- |
| Noul | 值本身。它就是"为真"的概率 |
| Choice | 你要据以行动的那个选项的概率，即 `probabilities[choice]` |
| Score | 决策取决于某一级时，对该级的概率设阈值；想先判断"这个答案清不清晰"时，看 `confidence` |

对 Choice 来说，选项数固定时置信度只是最高概率的一个变换，同时检查两者不会带来新的信息。而且**同样的置信度在不同选项数下含义不同**：置信度 0.5 在两个选项时对应最高概率 0.75，在三个选项时是 0.67，在十个选项时只有 0.55。

```python
action = response.answers["action"]
p = action.probabilities[action.choice]  # 所选选项正确的概率

if p < 0.67:
    route_to_human(user_message)   # 模型真的不确定，别猜
elif action.choice == "check_balance":
    show_balance(account_id)       # 低风险，错了也能挽回
elif action.choice == "approve_transfer":
    if p > 0.93:
        confirm_then_execute(account_id)
    else:
        ask_user_to_confirm(account_id)
```

同一个系统里，不同动作应该用不同阈值，取决于做错的后果。阈值没有通用值，**从保守的值起步，用自己的数据测，再调**。

## 用结构化的方式提问

`instructions` 和 `criteria` 里的描述都可以是字符串、对象或数组。短而清楚的问题用字符串就够了；出现下面三种情况时，结构会帮上忙：

- 问题需要背景或示例。一大段背景、一组示例输入，放进有名字的字段里，代码可以增删它们而不用重写问题。
- 问题的一部分来自你的代码。数据库里查出来的一条记录，原样放进它自己的字段，不要拼进字符串模板。
- 几个问题的指令很相似。把差异化的补充数据放进字段里，让每个问题保持独立。

比如给容易混淆的两个选项写"覆盖什么 / 不覆盖什么 / 几个例子"，能把边界划得更清楚：

```python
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
)
```

各个选项用同样的字段名（`what` / `not_for` / `examples`），模型才能直接对比它们。处理深层分类树时也是同一个思路：每一层问一个 Choice，选项的描述写成该子节点的子树，让模型在做决定之前看到每个分支下面有什么。

## 速查表

<div className="table-scroll">

| | Choice | Score | Noul | Box |
| --- | --- | --- | --- | --- |
| 问的是什么 | 属于哪一类 | 在量表上的位置 | 命题是否成立 | 在图里的位置 |
| `criteria` | 对象：选项 → 描述或 `null` | 有序数组：等级描述 | 可选：`true` / `false` 的描述 | 无 |
| 数量范围 | 最多 255 个选项 | 2–10 级 | — | 每题一个框 |
| 返回 | `choice`、`probabilities`、`confidence` | `score`、`probabilities`、`confidence`、`legend` | `noul` | `box`、`confidence` |
| 对应的代码结构 | `switch` / 枚举 | 排序、阈值比较 | `if` | 裁剪坐标 |
| 状态 | 稳定 | 稳定 | 稳定 | 实验性，需 1.14+ |

</div>

"对应的代码结构"一行的说法来自 TypeSafe 创始人在 [Latent Space 播客](https://latent.space/p/jev)里的解释：Choice 对应枚举上的 `switch`，Noul 对应 `if`，Score 对应排序和比较。这也正是"System One 模型"这个提法的用意——把智能变成能嵌进控制流的原语。

## 延伸阅读

- 官方文档：[Choice](https://docs.typesafe.ai/primitives/choice)、[Score](https://docs.typesafe.ai/primitives/score)、[Noul](https://docs.typesafe.ai/primitives/noul)、[Box](https://docs.typesafe.ai/primitives/box)
- [Confidence](https://docs.typesafe.ai/confidence)——置信度与概率的区别，官方写得很透
- [State](https://docs.typesafe.ai/concepts/state)、[Advanced: structure](https://docs.typesafe.ai/primitives/advanced)——怎么组织输入
- 下一步：[使用模式](./patterns.md)
