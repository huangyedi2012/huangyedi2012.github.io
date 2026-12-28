---
slug: /open-source/clef
sidebar_position: 3
title: Clef 与 Clef-flash
description: Cloudflare 的 Clef：冻结 Qwen3.8-27B/3.5-9B + 约 1.28 亿参数 joint schema head + LoRA r=256，标签平滑 CE + Brier，RLCD 作次级目标；prefill-only、带视觉、Apache-2.0
keywords: [Clef, Clef-flash, Cloudflare, joint schema head, evidence routing, label smoothing, Brier, RLCD, LoRA r256, vision, Workers AI]
---

# Clef 与 Clef-flash

> **开发方 · Cloudflare（Workers AI 团队）**：全球云与网络公司，Workers AI 是其 serverless AI 推理平台；Clef 由该团队发布，已用于内部威胁情报等场景，托管于 Workers AI。

Cloudflare 于 2026 年 10 月开源的两个决策模型：**Clef**（27B）与 **Clef-flash**（9B），与 Jev / SystemOne API 完全兼容。主打三点——带**视觉编码器**（可处理图片与视频帧，Jev 当时仅文本）、官方口径 **64k 上下文**（Jev 32k）、以及一次 **prefill-only 前向**就把所有问题的所有选项概率并行算完，不生成任何 token。

| 项目 | 内容 |
| --- | --- |
| 基座 | Clef：Qwen3.8-27B（冻结）；Clef-flash：Qwen3.5-9B（冻结），均含视觉编码器 |
| 读出/路由头 | Joint schema head，约 1.28 亿参数（width 1024、16 头、2 层 evidence routing + 4 层 cross-field Transformer）；两档共用配置 |
| 数据 | 内部合成数据：对字段顺序、提示词、schema 结构做排列组合（规模未公开） |
| 损失 | 标签平滑交叉熵 + Brier 为主；**RLCD 作次级优化目标** |
| 训练方式 | 冻结基座，联合优化 joint schema head + rank-256 LoRA；算力/步数未公开 |
| 结果 | BANKING77 macro-F1 **94.20**（Jev 79.74）；WorkflowEvals 4 项中 3 项胜 Jev；中位延迟 209.3 ms（flash 38.8 ms，Jev 524.1 ms） |
| 榜单 | Clef **=19** · Full 54.92 / Public 61.71（flash =29 · Full 44.43） |
| 许可 | Apache-2.0；权重在 Hugging Face，也可托管于 Workers AI |

## 1. 模型结构

![Clef 与 Clef-flash 架构：输入拼成一条序列 → 冻结 Qwen 基座 prefill-only → joint schema head（span 表示、evidence routing、cross-field attention、schema-bound scoring）→ 每题 softmax 输出概率](/img/clef-architecture.svg)

*图：依据 Cloudflare 官方博客与 Hugging Face 发布代码（`joint_schema_model.py`、`joint_head_config.json`）绘制。*

### 与前作 / 同行的差异

Cloudflare 此前做过一个 DiffusionGemma 决策模型实验：把生成过程暴露的 logprobs 当作确定性概率。Clef 沿用"不生成文本、直接读数"的思路，但换了路线——基座换成 Qwen，并在冻结基座之上加了一个专门的后训练头。与 Jev 相比，公开的差异有三点：

- **多模态**：带 Qwen 视觉编码器，输入支持图片和视频帧；Jev 当时只做文本。
- **上下文**：博客宣称 64k（Jev 32k）。不过参考实现 `encode_record` 默认 `max_length=16,384`，SGLang cookbook 也按 16,384 截断——实际可用长度以部署配置为准。
- **接口**：与 Jev / SystemOne 完全兼容，改端点、密钥和模型名即可切换。

### 输入：一次请求拼成一条序列

参考实现里的序列排布是：

1. **system 提示**：要求读完整 state 和 schema、联合决策每个字段、每题只能选一个允许选项；
2. **`STATE:` + 媒体 + state**：state 可以是字符串或任意 JSON；有图片/视频时，媒体 token 放在 state 之前，state 本体用紧凑 JSON 渲染；
3. **`SCHEMA FIELDS:`**：每个问题一个 `FIELD n`，写明 `ID`、`TYPE`（`noul` 是/否、`choice` 多选一、`score` 有序量表）、`INSTRUCTION`，以及 `ALLOWED OPTIONS`（每个选项由 `option_id` 和描述组成）；
4. **assistant 前缀**：`JOINT SCHEMA DECISIONS:`——后面没有任何要生成的答案，这个前缀只是给模型一个读出位置。

### 冻结基座：prefill-only，不解码

基座保持原样（训练时冻结），一次前向读完整条序列（`use_cache=False`），只取**最后一层隐状态** $H$。Clef 与 Clef-flash 的差别只有基座规模和对应隐状态维度（5120 / 4096）——两档的读出/路由头配置相同：宽度 1024、16 个注意力头、2 层 evidence routing、4 层 cross-field Transformer、FFN 4096；bf16 权重文件约 256 MB，折合约 1.28 亿参数。

### Joint schema head：从隐状态到选项概率

头部的数据流分三步，对应官方博客总结的三个关键词——**option-specific evidence routing、joint cross-field attention、schema-bound scoring**：

- **抽取 span 表示**：把整条序列的隐状态投成 memory；问题指令的 token 均值作为问题向量 $q$，每个选项描述的 token 均值作为选项上下文 $c$，序列最后一个 token 的隐状态作为全局向量 $g$。另外，取每个选项 token 在基座输出 embedding 里的均值作为 **lexical 向量 $l$**——这是后面"词汇先验"的来源。
- **证据路由（2 层）**：每个选项构造自己的 query $= W_c c + W_l l + W_q q$，用 2 层带 FFN 的跨注意力从整条 state 的 memory 里读出与**这个选项相关**的证据，得到选项表示 $e$。不是先压缩 state，而是每个选项各自去原文里找依据。
- **字段汇总与跨字段联合（4 层）**：把同一问题的选项证据加权汇总回字段，再拼上问题向量、全局向量和问题类型 embedding，得到字段表示；4 层 Transformer 让字段之间互相 cross-attend，也继续读 state——所以"催不紧急"和"派给哪个团队"可以共同参考同一段证据。
- **schema-bound scoring**：每个选项的 logit 由两部分相加：

$$
\text{logit}_{q,o} = \underbrace{\alpha \cos\!\big(l_o,\ \operatorname{norm}(q+g)\big)}_{\text{词汇先验}} + \sigma(\gamma)\cdot\underbrace{\Big[\beta \cos\!\big(\operatorname{norm}(f_q),\operatorname{norm}(e_o)\big) + \operatorname{MLP}\big([f_q,e_o,f_q\odot e_o,|f_q-e_o|]\big)\Big]}_{\text{联合打分}}
$$

其中 $f_q$ 是字段表示、$e_o$ 是选项表示，$\alpha,\beta$ 是训练得到的尺度（代码里用指数参数并封顶 100），$\gamma$ 是控制联合分权重的门控。最后**每题只在 schema 允许的选项上做一次 softmax**，得到概率；没有任何自由文本输出，也不存在输出解析。

## 2. 损失函数

官方博客只给了损失组成的文字描述，**具体权重与 RLCD 奖励的精确公式没有公开**。下面解释各部分的含义与标准写法（标准公式为本站补注，非官方原文）。

训练时冻结 Qwen 基座，联合优化 joint schema head 与 rank-256 的 LoRA 适配器；数据来自内部合成集，对字段顺序、提示词和 schema 结构做排列组合。

### 主损失：标签平滑交叉熵 + Brier

对每个问题的允许选项集合 $K$，设模型 softmax 后的概率为 $p_\theta(k\mid x)$，金标为 $y$：

**标签平滑交叉熵**让模型学对答案，同时不把概率逼成非 0 即 1 的极端值：

$$
\mathcal{L}_{\text{LS-CE}} = -\sum_{k=1}^{K}\Big[(1-\varepsilon)\,\mathbb{1}[k=y] + \frac{\varepsilon}{K}\Big]\log p_\theta(k\mid x)
$$

其中 $\varepsilon$ 是平滑系数（官方未公布取值）。博客中的 "valid schema outputs" 指只在当前问题允许的选项上归一化和计损，因而天然满足"只输出合法选项"的约束。

**Brier 分数**直接惩罚概率与 one-hot 真值的平方差，作用是把概率校准拉回来——选对但过度自信同样会扣分：

$$
\mathcal{L}_{\text{Brier}} = \frac{1}{K}\sum_{k=1}^{K}\big(p_\theta(k\mid x)-\mathbb{1}[k=y]\big)^2
$$

两项如何加权、以及是否有校准温度等细节，官方博客均未披露。

### 次级目标：自研 RLCD

Cloudflare 把 **RLCD**（Reinforcement Learning for Calibrated Decisions，为校准而强化学习）作为**次级优化目标**，叠加在上述监督损失之上。官方只点明三条奖励/约束设计，没有给出实现细节：

- **相邻有序选项给部分分**：对 `score` 这类有序量表，选到相邻档位不是全错，按距离给 partial credit——避免把"差一档"和"完全相反"同样惩罚；
- **整条记录全对才给奖励**：一个请求里多个字段必须全部精确命中才算 fully precise record，鼓励字段之间的联合正确，而不是各字段独立碰运气；
- **reference penalty 防漂移**：相对参考模型加惩罚项，约束优化后的分布不要偏离太远——这是 RL 微调里常见的 KL 类锚定思路（具体形式官方未说明）。

工程定位上，RLCD 只是锦上添花的次级目标，主信号仍是上面的标签平滑 CE + Brier。RLCD 一族的整体思路可对照 [RLCD 与强化学习路线综述](./overview.md)。

:::note[官方未披露]
合成数据规模、平滑系数、三项损失的权重、RLCD 的奖励公式与优化算法（PPO / GRPO 等）、训练硬件与时长均未公开。博客中的"精度与泛化更好"是定性描述，未附消融数字。
:::

## 3. 工程优化

### 推理侧

- **一次 prefill、零解码**。所有问题的每个选项都由同一次条件前向并行打分，输出 token 数为 0——生成延迟不存在，耗时集中在一次 prefill。博客给的 43 项基准中位延迟：Clef **209.3 ms**、Clef-flash **38.8 ms**、Jev 524.1 ms；p95 分别是 238.6 / 122.4 / 536.0 ms。flash 用 9B 基座把中位延迟压到 38.8 ms，代价是部分基准掉点（如 CLINC150+OOS 从 97.43 降到 66.77）。
- **视觉编码器直接吃图 / 视频帧**。多模态样本与纯文本样本可以在同一批里混跑（`encode_record` 接受 `images` / `videos` 与 `media_kwargs`）；不含媒体时参考实现会跳过视觉塔，只走文本部分。
- **部署形态**：权重是标准 safetensors + 一个 `joint_head.safetensors`；SGLang 通过识别 `joint_head_config.json` 以 embedding 模式加载，暴露 `/v1/systemone`。按 SGLang cookbook，单卡（H200 / B200 / B300）BF16、TP=1 即可跑，且这种模式下会关闭 radix cache、chunked prefill 和 CUDA graphs。参考实现默认输入上限 16,384 token（见上文与"64k"口径的差异）。
- **Workers AI 托管**：官方托管服务部署在 Cloudflare 边缘 GPU 上，主打低网络延迟，并承诺不读取、不存储、不训练客户请求与响应（使用其微调服务时除外）。

### 训练侧与微调平台

- **只训头和 LoRA**。冻结基座、训练 joint schema head + rank-256 LoRA，降低后训练成本；不过优化器、批大小、学习率、训练 token 数等均未披露。
- **数据增强**：合成数据对字段顺序、提示词、schema 结构做排列组合——针对决策模型常见的"位置 / 呈现方式偏好"，让模型不依赖某个固定顺序。
- **RL 微调服务**：Cloudflare 同时发布了一条面向客户的 RL 微调流水线——AI Gateway 采集请求 → Workers AI 用 Clef 生成 rollouts → Containers 里做 RL sandbox 回放与打分 → Trainer 更新权重 → Workers AI（BYO Model）重新部署。博客举的 Cloudflare 内部场景包括 Trust & Safety 审核、工单分流、Bot 判定等。

## 评测（博客自报）

| 基准 | Clef | Clef-flash | Jev | Kev 9B |
| --- | --- | --- | --- | --- |
| BFCL case exact | 98.47 | **98.76** | 95.75 | 94.51 |
| API-Bank accuracy | 91.93 | **93.11** | 88.19 | 56.30 |
| BANKING77 macro-F1 | **94.20** | 90.93 | 79.74 | 84.83 |
| CLINC150+OOS macro-F1 | **97.43** | 66.77 | 89.27 | 79.03 |
| When2Call accuracy | 72.37 | 65.58 | **80.97** | 49.62 |
| Amazon ESCI macro-F1 | **57.48** | 57.39 | 55.21 | 49.22 |
| WorkflowEvals（4 项） | 3/4 项胜 Jev | 1 胜 1 平 2 负 | — | — |

延迟（43 基准）：median 209.3 ms（Clef）/ 38.8 ms（flash）/ 524.1 ms（Jev）；p95 238.6 / 122.4 / 536.0 ms。完整的 43 项逐项分数见 HF 模型卡与[在线榜单](https://clef-evals.workers-ai-mle.workers.dev)。

## 部署

权重在 Hugging Face 的 [`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef) 与 [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash)，Apache-2.0；也可以直接在 Workers AI 上调用。本地用 SGLang 起服务：

```bash
sglang serve --model-path Cloudflare/clef --host 0.0.0.0 --port 30000
```

请求发给 `/v1/systemone`，返回结构与 Jev 相同。Cloudflare 称它与 Jev **完全接口兼容**，换过去只需改端点、密钥和模型名。

## 小结

Clef 与 Clef-flash 把"直接读概率"的决策模型做成了 encoder 形态：冻结 Qwen3.8-27B / Qwen3.5-9B，再加一个约 1.28 亿参数的 joint schema head，用 evidence routing + cross-field attention + lexical prior 的 schema-bound scoring，一次 prefill 并行给出所有问题的选项概率，还附带视觉输入和 Jev 兼容接口。训练上以标签平滑 CE + Brier 为主、RLCD 为次级目标，只训头和 rank-256 LoRA，方法公开到"级"而没有数字级消融。工程上最值得借鉴的是 prefill-only、零解码的推理形态，以及把 head 单独落成 safetensors、让 SGLang 以 embedding 模式原生接入。短板是数据规模、损失权重和 RLCD 公式均未公开，且参考实现默认 16k 上限与博客宣称的 64k 上下文存在口径差。

## 原文

- [Introducing Clef: our open-source decision models, and new RL fine-tuning platform](https://blog.cloudflare.com/clef-decision-models)
- 权重与模型卡：[`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef) · [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash)
- 发布代码：[`joint_schema_model.py`](https://huggingface.co/Cloudflare/clef/blob/main/joint_schema_model.py) · [`joint_head_config.json`](https://huggingface.co/Cloudflare/clef/blob/main/joint_head_config.json)
- [SGLang cookbook：Clef](https://docs.sglang.io/cookbook/autoregressive/Cloudflare/clef) · [Cloudflare Workers AI 文档](https://developers.cloudflare.com/workers-ai/models/clef/) · [在线评测](https://clef-evals.workers-ai-mle.workers.dev)
- 微调插件：ms-swift 已接入（`--model_type clef`，`smooth_brier`）——[Decision 最佳实践](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md)
