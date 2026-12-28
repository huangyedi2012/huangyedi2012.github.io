---
slug: /open-source/perplexity-decider
sidebar_position: 3
title: Perplexity Decider
description: Perplexity 的 Decider 家族（v1.3）：Qwen3.8-27B 全参微调 + 255 行独立 readout、full-attention 层双向、每题 marker 处读出；separate / isolated 两种前向模式，单一温度校准；flash 版从 27B 蒸馏；权重 gated，训练损失未公开
keywords: [Perplexity Decider, pplx-decider, Qwen3.8-27B, Qwen3.5-4B, 蒸馏, readout, joint-chunked-readout, noncausal, 双向注意力, tasksource, locate, gated]
---

# Perplexity Decider

> **开发方 · Perplexity AI**：旧金山的 AI 搜索公司，以答案引擎闻名；Decider 是其官方开源的决策模型家族（Apache-2.0，权重 gated），面向 agent 路由、分类这类内部高频判断。

Perplexity AI 的 Decider 决策模型家族，受 Jev 的"共享 state + 带选项问题"协议启发。v1.3 于 2026-11-12 发布，含 27B 主模型与蒸馏的 flash（4B）两个尺寸，并新增第四种问题类型 **locate**（逐字 span 抽取）。资料分两档：**模型卡与随包 `pplx_decider` 源码完整公开**（本文架构部分全部以此为准）；**官方博客正文有反爬未能直接抓取**，训练与评测数字转引自引用博客的二手报道（下文标"博客口径（转引）"），损失公式官方至今未披露。

| 项目 | 内容 |
| --- | --- |
| 基座 | v1.3：**Qwen3.8-27B** 微调（BF16 权重约 49 GiB）；flash-v1.3：**Qwen3.5-4B**（约 8.5 GiB，官方标注从 27B 蒸馏） |
| 结构 | 骨干 + 独立 readout（BF16 `[255, hidden]`）；full-attention 层**非因果**、linear-attention 层保持因果；协议 `joint-chunked-readout-v1`（version 4） |
| 数据 | 致谢声明"很大一部分增益来自 **tasksource** 数据"（Sileo 2024）；其余训练细节未公开 |
| 校准 | held-out 校准数据上拟合的**单一温度**（`decision_config.json`） |
| 能力 | choice / noul / score + v1.3 新增 locate；图像输入（每张 ≤1.6 MP）；零解码，`output_tokens = 0` |
| 结果 | 博客口径（转引）：63 个 query 分类任务平均 **91.6%**；100 万抽样生产请求（2,318,887 题）**93.98%** 与前沿 judge 一致 |
| 榜单 | Jev Decision Index 0.4.1：v1.3 **=7** · Full 67.67 / Public 69.72；flash =19 · Full 55.14；AA Decision Index 70 / 64 |

## 模型结构

![Perplexity Decider 架构：state 与每题一个分支拼成序列（分支以 fim_suffix 标记结尾），进入 Qwen3.8-27B 骨干（full-attention 层双向、线性注意力保持因果），在每个 marker 处取隐状态，经 255 行独立 readout 打分，题内除温 softmax 输出概率；separate 模式每题一条序列、isolated 模式整请求一条序列且 state 只编码一次](/img/pplx-decider-architecture.svg)

*图：从上到下是五段——typed 输入、两种前向模式、骨干与注意力改造、marker 处读出、类型化输出。flash 版同构，只是骨干换成蒸馏来的 Qwen3.5-4B。*

### 骨干：Qwen3.8-27B 微调 + full-attention 双向化

v1.3 在 Qwen3.8-27B 上微调（模型卡标注 `finetune`），checkpoint 是**完整骨干 + 独立 readout**，没有 adapter 文件——和 Clef（冻结 Qwen + 后训练头）不同，Decider 动的是整个骨干。真正决定它行为的是注意力掩码的改法：

- **full-attention 层全部 noncausal**：state 与题目整段互相可见。动机很直接——决策模型不做自回归生成，序列是被当 encoder 用的；causal 掩码只为"逐 token 写下一个词"服务，而 Decider 的任务是"读完全部上下文，在 marker 处打分"，让靠前的 state 片段也能看到后面的问题与选项，才符合这个用途。模型卡特别警告：**默认 causal 推理无法复现此 checkpoint**——拿它当普通因果 LM 加载会得到错误结果；
- **linear-attention 层保持因果**：hybrid 骨干里的线性注意力（递归状态）维持原样。这套"全注意力双向化 + 线性注意力不动"的改法与站内其他 hybrid 方案同源（[vLLM-SR d3](../vllm-sr-d3.md)、[GLiDE](./glide.md)、[StartLux Instant](../rlcd/startlux-decision.md)），博客口径也把 bidirectional attention 列为 v1.3 相对 v1.2 增益的第一来源（转引）。

长度上限：训练序列最长 **30,720 token**；推理默认 `max_length` 32,768，**输入从不截断**——单题加 state 超限直接抛 `LengthError`，让你自己决定缩短 state 还是调低图片 `max_pixels`。

### 读出：255 行独立决策头，marker 处取隐状态

- **readout 与语言建模解耦**：`readout.safetensors` 是 BF16 的 `[255, hidden]` 矩阵，**不是全词表 lm_head**；第 $i$ 行对应 `decision_config.json["token_ids"][i]` 里那 255 个单 token 答案码（A、B、…、JT）。输出空间恒定且极小，独立小头让"读出概率"这件事不依赖全词表的 lm_head logits；
- **读出位置**：每个问题的 `<|fim_suffix|>` marker（一题一个），不是序列最后一个 token。协议 `joint-chunked-readout-v1`（version 4）以 `<|fim_suffix|>` 为读出标记、`<|fim_middle|>` 为分隔；分词前会把用户文本里的字面特殊 token 中和掉，所以**正文再长也伪造不出 marker**；
- **打分与归一**：在该 marker 位置取末层隐状态 $h$，本题第 $k$ 个选项码的原始分数是 readout 行与 $h$ 的内积：

$$z_k = w_k^\top h$$

- 排序场景有个官方小技巧：二分类（noul）不要直接比概率——概率经温度与 softmax 会饱和成"平手"；用 logit margin $z_{\text{true}} - z_{\text{false}}$ 做排名更稳。

### 序列布局：separate 与 isolated

Decider 同一请求可以带任意多题。怎么把"多题 + 一个 state"排进前向，有两种模式，答案会不一样：

| | **separate（默认）** | **isolated（训练时布局）** |
| --- | --- | --- |
| 序列切法 | 每题一条序列：state（+图片）+ 该题 | 整个请求一条序列 |
| state 编码次数 | M 题读 M 次 | 只读 1 次 |
| 题目互相可见 | 否 | 题目读 state + 自己；**state 也读题目** |
| 答案性质 | 只由 state + 本题决定；增删、重排其他题不影响本题 | 随题目集合轻微漂移：1.5–2.2% 的 top 答案与 separate 不同 |
| 定位 | **官方所有评测分数都用它测** | 多题共享超长 state、重复读 state 成本要紧时用 |

为什么默认是 separate：决策结果要可组合——路由系统里同一份工单今天问三题、明天问五题，已答的题不该因为题目集合变了而变答案。代价是长 state 读 M 遍的算力；isolated 就是省这笔钱的选项。官方建议：除非成本真的要紧，否则用 separate，并把每题需要的信息都放 state 里、不要放进另一题。

图片的可见性与 state 相同：置于请求文本之前、每题可见；每张按比例缩到 ≤1,638,400 像素（1.6 MP ≈ 1,600 个序列位置），几张图就翻几倍地计入长度上限。checkpoint 的训练与评测都按保存的这个值做。

## 训练目标与损失

这一节的公开程度是全站收录方案里偏低的，按可信度分层记录：

**27B 主模型（v1.3）**。官方披露的是数据与配方方向，不是公式：tasksource 数据（README 致谢"很大一部分增益来自"）、全量骨干微调、双向注意力，以及博客口径的"更干净的决策训练数据 + 改进的训练配方"（转引）。**损失函数官方资料未披露**。对照 Jev 生态的通行做法（对答案码的交叉熵、教师分布 KL、proper scoring rule——见[蒸馏路线综述](./overview.md)），Decider 具体落在哪一格没有证据，不猜。

**flash（v1.3）**。模型卡只写了一句 "distilled from the 27B model"。二手报道（转述官方博客）称是对教师**输出概率做 KL 蒸馏、而非只用硬标签**；若按此口径，目标形式是：

$$\mathcal{L}_{\text{KD}}(\theta)=\frac{1}{N}\sum_{n=1}^{N}\mathrm{KL}\bigl(q_{\text{27B}}(\cdot\mid x_n)\,\bigl\|\,p_\theta(\cdot\mid x_n)\bigr)$$

其中 $q_{\text{27B}}$ 是 27B 教师在某题有效选项上的分布，$p_\theta$ 是 4B 学生。注意：这是**二手口径的公式**，官方没有给出权重与温度等细节。

**训练后的校准衔接**。训练结束还有一道独立工序：在 held-out 校准数据上拟合**单一温度** $T$，写进 `decision_config.json`。推理时每题的有效选项集 $\mathcal{V}_q$ 上做除温 softmax：

$$p(k\mid x,q)=\frac{\exp(z_k/T)}{\sum_{j\in\mathcal{V}_q}\exp(z_j/T)}$$

`decide()` 自动完成"除一次温 + 归一"；`logits()` 返回的是未除温的原始 readout logits，绕过 `decide` 直接用时要自己先除 $T$、且不把未用到的码放进 softmax。官方对"单一温度"的局限性说得很直白：一个 $T$ 不可能对所有任务都对——**依赖概率值（而非排名或 top-1）的应用，应该再用自己的流量校准一遍，按任务设阈值通常比全局温度更好**。

## 工程优化

### Fast path：打包 + 编译 + CUDA graphs

`Decider.from_pretrained(..., fast=True)` 把很多序列打进同一个前向并用 `torch.compile` 编译解码器，三个尺寸、两种模式都支持：

| 模式 | 提速 | top 答案与参考实现一致率 |
| --- | --- | --- |
| separate（附加 CUDA graphs replay） | **1.7–1.9×** | 99.6–99.7% |
| isolated | **9–18×**（比 separate fast 还快） | 99.4–99.8% |

与参考路径的微小差异是 BF16 batching 噪声（平均 $|\Delta p|\approx 0.002$）；默认路径单请求调用与官方评测实现复现到 $3\times10^{-7}$。启动时调一次 `warmup()` 提前编译。isolated 之所以快得多，正是"state 只读一次"的红利——9–18× 也量出了 separate 模式重复读 state 的隐性成本。

运维细节：同一实例的 `decide()/logits()/warmup()` 由内部锁串行（含 locate adapter 的按需加载），并发调用安全但要吞吐就开多个实例；OOM 时调低 `batch_tokens`；要 bit 级稳定结果就单请求单调用。

### Locate：v1.3 新增的逐字 span 抽取

`"type": "locate"` 从 state 里抽**逐字**片段，返回字符偏移 `start`/`end`（end exclusive）、`text` 与分数，且保证 `state[start:end] == text`；没有匹配就返回空列表，而不是硬编一个 span。问题键是默认标签，`instructions` 可以替换或细化它。设计定位是 NER、PII 检测、抽取式 QA 这类要"原文偏移 + 审计轨迹"的场景——生成式抽取爱改写，locate 契约不允许改写。

工程上它有自己的形态：locate 由一个**按需自动加载的 adapter** 实现；locate 类问题单独成组一起跑、可经共享 state 相互影响；与 decision 问题混在同一请求时要**分两次前向**（两种问题类型各一次），比纯决策请求多一截延迟——拆成两个 `decide()` 调用省不掉这两次前向。上限 128 题/请求，与决策共用 `max_length`（默认 32,768）。

### 部署形态

| | v1.3（27B） | flash（4B） |
| --- | --- | --- |
| BF16 权重 | 约 49 GiB | 约 8.5 GiB |
| 定位（博客口径，转引） | 错误代价高、rubric 复杂的判断 | 高频路由，延迟与成本优先 |
| API 价格（AA 口径，转引） | 0.02 美元 / 百万输入 token | 0.01 美元 / 百万输入 token |

推理形态与 Jev 一致：**一次 prefill 出全部答案，`output_tokens = 0`**，耗时集中在 prefill，没有解码延迟。权重 Apache-2.0 但 HF 仓库 **gated**，需 token 认证后下载：`perplexity-ai/pplx-decider-v1.3`、`pplx-decider-flash-v1.3`；`release-manifest.json` 记录文件校验和。另有第一方 Decisions API 与 OpenRouter 路由（发布时曾有限时免费窗口）。

## 结果

**官方口径（转引自二手报道，vendor-reported，注意甄别）**：

- 63 个 query 分类任务平均 **91.6%**（参照标签由前沿 LLM judge 重标注）；
- 100 万抽样生产 API 请求（2,318,887 题）上 **93.98%** 与前沿 judge 一致；
- 17 个域外抽取任务上，两个尺寸都胜过通用抽取模型；
- 博客还给了个内部安全审计案例：7,000 个 agent 会话、一天读约 10 亿 token、沉淀 14 条规则修订——展示 locate + 廉价决策扫描在超大规模下的用法。

**第三方榜单（与上面不是同一套题，不可直接互比）**：

- Jev Decision Index 0.4.1（2026-12-12 快照）：v1.3 **=7**（Full 67.67 / Public 69.72），flash =19（Full 55.14）——同一快照上 Jev 1.14 本尊排在 =14，见[开源方案总览](../overview.md)；
- Artificial Analysis Decision Index：v1.3 = 70（22 个模型中 #6），flash = 64（#13，比 v1.2 的 60 涨 4 分）。

**独立研究**：

- 展示敏感性审计（[arXiv 2611.06384](https://arxiv.org/abs/2611.06384)）把 Jev、Clef Flash、Perplexity Decider 放在原生 choice/score 接口下，用 9,000 条多重标注样本测答案对提示呈现方式的稳定性；
- P(Yes) 测试时扩展（[arXiv 2610.25474](https://arxiv.org/abs/2610.25474)）：不改权重、只在各模型自己的 Yes/No 分数上做搜索，把 Perplexity Decider 等 16 个决策模型的 per-blank 准确率提高 4.0–13.0 个点。

## 原文

- [Perplexity Decider 博客](https://www.perplexity.ai/hub/blog/perplexity-decider)（反爬，本文评测数字转引自引用它的二手报道）
- [pplx-decider-v1.3 模型卡](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) · [pplx-decider-flash-v1.3 模型卡](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3)（本文架构与工程部分的一手依据）
- [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index)（[源码](https://github.com/apolinario/decision-index)）
- [explainx.ai 对 v1.3 发布的报道](https://explainx.ai/blog/perplexity-pplx-decider-v1-3-locate-extraction-november-2026)（二手，引用官方博客数字）
- [tasksource（Sileo 2024）](https://github.com/sileod/tasksource)
