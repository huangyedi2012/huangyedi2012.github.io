---
sidebar_position: 3
title: 快速上手
description: 5 分钟跑通第一个 Jev 请求：安装 SDK、发起调用、读懂概率与置信度，以及如何把 SDK 指向本地开源模型
keywords: [Jev 快速上手, typesafe-sdk, "@typesafe-ai/sdk", System One API, Jev 教程]
---

# 快速上手

本文对应官方的 [Quick start](https://docs.typesafe.ai/introduction/quickstart)，代码均取自官方文档。示例发送一条客服工单，在一次请求里问三个问题：该转给哪个团队、客户有多愤怒、是否紧急。

## 1. 准备 API Key

在 [TypeSafe 控制台](https://console.typesafe.ai/keys) 创建 API Key，写进环境变量 `TYPESAFE_API_KEY`：

```bash
mkdir typesafe-quickstart
cd typesafe-quickstart
export TYPESAFE_API_KEY="your-api-key"
```

不想写代码也可以先玩：控制台里的 [Playground](https://console.typesafe.ai/playground) 可以直接在浏览器里粘贴 state、添加问题、查看答案。

## 2. Python

建议用 Python 3.11 或更高版本（官方文档写的是 3.10+，但当前的 PyPI 包要求 3.11+）。

```bash
python3 -m venv .venv
.venv/bin/pip install typesafe-sdk
```

用 [uv](https://docs.astral.sh/uv/) 的话，等价命令是 `uv init --bare` 和 `uv add typesafe-sdk`。

保存为 `route_ticket.py`：

```python
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

ticket = "Our API integration started returning 500 errors on every request about 20 minutes ago, and we can't process any customer orders until this is fixed."

with TypeSafeClient(model="jev-latest") as client:  # Reads TYPESAFE_API_KEY.
    response = client.system_one(
        state=ticket,
        questions={
            "department": Choice(
                instructions="Which team should handle this",
                criteria={
                    "billing": "Payment or subscription issues",
                    "technical": "Bugs or integration problems",
                    "sales": "Pricing or account questions",
                },
            ),
            "frustration": Score(
                instructions="How frustrated the customer appears",
                criteria=[
                    "Calm, just stating facts",
                    "Frustrated but civil",
                    "Very angry, strong language",
                ],
            ),
            "is_urgent": Noul(
                instructions="The message conveys urgency or time-sensitivity",
            ),
        },
    )

print(response.choices["department"].choice)
print(response.scores["frustration"].score)
print(response.nouls["is_urgent"].noul)
```

运行：

```bash
.venv/bin/python route_ticket.py
```

输出（示例值，不同版本之间可能变化）：

```text
technical
0.59
0.99
```

注意三件事：

- **包名是 `typesafe-sdk`，导入名是 `typesafe_sdk`。** PyPI 上另有一个叫 `jev` 的第三方库（把 Python 函数定义编译成 Jev 查询的装饰器），并不是官方 SDK，别装错。
- 三个问题写在一个 `questions` 字典里，键（`department`、`frustration`、`is_urgent`）是你自己起的 ID。**ID 不会发给模型**，只用于在响应里找回对应的答案。
- 答案按类型分开放：`response.choices[...]`、`response.scores[...]`、`response.nouls[...]`。也可以统一用 `response.answers["department"]` 访问。

需要异步时把 `TypeSafeClient` 换成 `AsyncTypeSafeClient`，写法是 `async with AsyncTypeSafeClient() as client:` 加 `await client.system_one(...)`。

## 3. JavaScript / TypeScript

需要 Node.js 22 或更高版本。

```bash
npm install @typesafe-ai/sdk
npm pkg set type=module
```

SDK 提供了 `choice`、`score`、`noul` 这几个小写辅助函数，比手写 JSON 对象更紧凑。保存为 `route_ticket.js`：

```javascript
import { choice, noul, score, TypeSafeClient } from "@typesafe-ai/sdk";

const ticket = "Our API integration started returning 500 errors on every request about 20 minutes ago, and we can't process any customer orders until this is fixed.";

const client = new TypeSafeClient({ defaultModel: "jev-latest" }); // Reads TYPESAFE_API_KEY.
const response = await client.systemOne({
  state: ticket,
  questions: {
    department: choice("Which team should handle this", {
      billing: "Payment or subscription issues",
      technical: "Bugs or integration problems",
      sales: "Pricing or account questions",
    }),
    frustration: score("How frustrated the customer appears", [
      "Calm, just stating facts",
      "Frustrated but civil",
      "Very angry, strong language",
    ]),
    is_urgent: noul("The message conveys urgency or time-sensitivity"),
  },
});

console.log(response.answers.department.choice);
console.log(response.answers.frustration.score);
console.log(response.answers.is_urgent.noul);
```

```bash
node route_ticket.js
```

在 TypeScript 里，SDK 会根据你的问题推断答案类型——`response.answers.department.choice` 的类型是 `"billing" | "technical" | "sales"`。

## 4. 直接调用 HTTP API

接口只有一个：`POST https://api.typesafe.ai/v1/systemone`。

```bash
#!/usr/bin/env bash
set -euo pipefail
: "${TYPESAFE_API_KEY:?Set TYPESAFE_API_KEY first.}"

curl --fail-with-body --silent --show-error \
  https://api.typesafe.ai/v1/systemone \
  -H "Authorization: Bearer $TYPESAFE_API_KEY" \
  -H "Content-Type: application/json" \
  --data-binary @- <<'JSON'
{
  "state": "Our API integration started returning 500 errors on every request about 20 minutes ago, and we can't process any customer orders until this is fixed.",
  "model": "jev-latest",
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
JSON
```

保存为 `route_ticket.sh` 后用 `bash route_ticket.sh` 运行。完整的原始响应长这样：

```json
{
  "model": "jev-1.14.0",
  "answers": {
    "department": {
      "type": "choice",
      "choice": "technical",
      "confidence": 1.0,
      "probabilities": {
        "billing": 0.0,
        "technical": 1.0,
        "sales": 0.0
      }
    },
    "frustration": {
      "type": "score",
      "score": 0.59,
      "confidence": 0.38,
      "legend": {
        "0": "Calm, just stating facts",
        "1": "Frustrated but civil",
        "2": "Very angry, strong language"
      },
      "probabilities": {
        "0": 0.41,
        "1": 0.59,
        "2": 0.0
      }
    },
    "is_urgent": {
      "type": "noul",
      "noul": 0.99
    }
  },
  "usage": {
    "input_tokens": 428,
    "output_tokens": 73
  }
}
```

## 5. 读懂返回结果

| 问题 | 字段 | 含义 |
| --- | --- | --- |
| Choice | `choice` | 概率最高的那个选项 |
| | `probabilities` | 每个选项的概率，加起来为 1 |
| | `confidence` | 由概率分布算出的 0–1 数字，分布越集中越接近 1 |
| Score | `score` | 量表上的期望位置。三级量表就是 0–2 之间的数 |
| | `legend` | 等级编号到你写的等级描述的对照表 |
| | `probabilities`、`confidence` | 同上，只是对象换成各个等级 |
| Noul | `noul` | 陈述为真的概率，0–1。没有单独的置信度字段 |

上例中 `score` 为 0.59 的意思是：41% 的概率在"平静"，59% 在"不满但克制"。它**不是**"愤怒程度 59%"。`score` 是由 `probabilities` 算出来的，所以做决策时最好同时看分布——详见[三种原语](./primitives.md)。

`model` 字段返回的是实际应答的版本号。`usage` 里输入 428 个 token、输出 73 个 token，而计费只看输入：按每百万输入 token 0.042 美元算，这次调用约 0.000018 美元。

:::tip[让编程 Agent 替你写集成]
官方提供了 Agent Skill，装上之后你的编程 Agent（如 Claude Code）就知道 Jev 的请求与响应结构：

```bash
npx skills add typesafe-ai/skills --skill typesafe-ai
```
:::

## 6. 换成本地开源模型

官方 Jev 是闭源的托管服务。如果你需要私有化部署、需要微调，或者只是想在本地跑一跑，可以用实现了同一套 `/v1/systemone` 接口的开源模型。以 [Kev](https://github.com/jaredpalmer/kev) 为例，启动本地服务后，SDK 的调用代码几乎不用改：

```python
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

client = TypeSafeClient(
    api_key="local",
    base_url="http://127.0.0.1:8009",  # 指向本地 Kev 服务
    model="kev-latest",
)
response = client.system_one(
    state="I was charged twice. Please fix this ASAP.",
    questions={
        "billing": Noul(instructions="Is this ticket about billing?"),
        "tone": Choice(
            instructions="What is the customer's tone?",
            criteria={"calm": None, "frustrated": None, "angry": None},
        ),
        "urgency": Score(
            instructions="How urgent is this ticket?",
            criteria=["can wait", "this week", "today"],
        ),
    },
)
print(response.nouls["billing"].noul)
print(response.choices["tone"].choice)
print(response.scores["urgency"].score)
```

也可以不改代码，统一用环境变量 `TYPESAFE_BASE_URL` 指定地址（Python 的 `base_url` 参数或 JavaScript 的 `baseURL` 参数优先级更高）。有哪些开源模型可选、各自适合什么场景，见[模型选型](./models.md)。

## 7. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| `401 Unauthorized` | API Key 缺失或无效，检查 `Authorization` 头 |
| `422 Unprocessable Entity` | 请求体校验失败，比如缺了必填字段、问题格式不对。响应体会指出是哪个字段 |
| `400 Bad Request` + `max_tokens_exceeded` | 超出上下文长度。默认每次请求 64k token、单个问题（state 加该问题）32k token |
| `429 Too Many Requests` | 超出速率限制（按组织计）。SDK 会自动退避重试 |
| `529 Overloaded` | 服务暂时过载，稍后重试 |

**生产环境请钉住版本号。** `jev-latest` 是个别名，TypeSafe 更新版本时它会跟着移动，答案可能在你没改代码的情况下变化。如果你按某个版本调过概率阈值，迁移前务必在自己的数据上重新验证：

```python
TypeSafeClient(model="jev-1.16.0")
```

也可以设置环境变量 `TYPESAFE_DEFAULT_MODEL`。各版本的区别见[模型选型](./models.md)。

## 下一步

- [三种原语](./primitives.md)：Choice / Score / Noul 的完整写法与读法。
- [使用模式](./patterns.md)：置信度门控、问题分解、与 LLM 配合。
