---
sidebar_position: 2
sidebar_label: 数据集清单
title: 可下载数据集清单
description: 阶段 2 的弹药库——先一张总表速查（名称挂下载链接 / 题型 / 规模 / 内容 / License / 出处），再对重点数据集展开详情（行业分布、题型分布、切分与使用注意），附禁入黑名单与不可下载清单，链接与 License 逐一核验（2026-12-30）
keywords: [数据集清单, typed-decisions, tasksource-jev-typed-decisions, Open-Jev, kev-suites, JevBench, 决策数据, 训练数据, license, 禁入黑名单]
---

# 可下载数据集清单

对应[训练计划](./overview.md)的阶段 2。页面结构：**§1 三张总表速查**（链接直接挂在数据集名称上，含 License 列）→ **§2 重点数据集详情**（行业分布、题型分布、切分与使用注意，凡标注"实测"的都是从原始数据现场统计的）→ **§3 禁入黑名单** → **§4 不可下载清单**。链接与 License 于 **2026-12-30** 逐一核验；"出自"列标注哪个开源方案用过它，"—"表示社区通用、不限任何方案。

**License 判定口径**：Apache-2.0 / MIT / CC0 = 宽松可商用；CC BY = 可商用需署名；**CC BY-SA = 可商用但传染**（衍生数据集须同方式共享，Kev 27B 点名的四个 share-alike 源即此类）；**CC BY-NC（🚫）= 禁止商用**；未声明（⚠️）= 先查源头，默认按不可商用对待。

**语种速览**：整体英语主导。含中文的数据源：**Open-Jev**（en / zh / tr，CC0 公有领域）、**ToolACE**（en / zh）、**MASSIVE**（51 个 locale，含 zh-CN / zh-TW）、**tasksource-jev-typed-decisions**（en + 多语）、metamorphic JevBench（英文题 + 823 条改写含中文翻译）、LMSYS-Chat-1M / Arena 偏好（多语混合，英语为主）。**纯中文的现成决策训练数据目前是空白**——训中文模型要么用 Open-Jev 的中文部分、要么把多语源重新浇铸成中文、要么按[六种手法](../02-training/open-source/overview.md#决策数据怎么造)自造。

## 1. 总表

### 1.1 决策格式现成数据（拿来就能跑训练）

| 数据集 | 题型 | 规模 | 内容 | License | 出自 |
| --- | --- | --- | --- | --- | --- |
| [typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) | 三题型混合 | 1,200 样本 / 6,000 决策 | 4 个业务域合成数据，一条 state 配 5 道类型化题 | Apache-2.0 | [Laya](../02-training/open-source/rlcd/laya.md) 微调集 |
| [Open-Jev](https://www.modelscope.cn/datasets/ZefanCai/Open-Jev)（ModelScope） | 三题型混合 | 全库约 41 万条（12 个 config，有重叠），每个 config 带 calibration / ood 切分 | ms-swift `--task_type decision` 默认语料，**en / zh / tr**（详见 §2.2） | **CC0（公有领域）** | [ms-swift Decision 最佳实践](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md) |
| [kev-suites](https://huggingface.co/datasets/jaredpalmer/kev-suites)（decision-v7） | 三题型混合 | 12,576 条 | 10 公开源 ×1,000 + 896 策略最小对 + 1,680 规则样例 | ⚠️ 未声明（商用前查 Kev 仓库条款） | [Kev](../02-training/open-source/supervised/kev.md)（0.8B–9B 全系） |
| [tasksource](https://huggingface.co/datasets/tasksource/tasksource) | 多种 | 数百个任务 | 任务元集合，需自行筛选 | Apache-2.0（**逐任务许可不同**，商用按源筛） | [FlexDM](../02-training/open-source/calibrated/flexdm.md) v2 · [Lev](../02-training/open-source/calibrated/lev.md) |
| [tasksource-jev-typed-decisions](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions) | 三题型混合 | default ~100 万 / full 255 万条 | 数百个 tasksource 任务重排的软目标语料，逐行带 license | 逐行标注（`license` / `license_use` 字段，商用按行筛） | tasksource 社区维护 |

```bash
huggingface-cli download LocalLLaMA/typed-decisions --repo-type dataset
huggingface-cli download jaredpalmer/kev-suites --repo-type dataset
huggingface-cli download tasksource/tasksource-jev-typed-decisions --repo-type dataset
modelscope download --dataset ZefanCai/Open-Jev   # ModelScope
```

:::caution[tasksource 与 tasksource-jev-typed-decisions 同源，别双用]
两个都是 tasksource 组织（同一作者）发布：后者是**前者任务集合的决策格式投影**（上游任务有重叠）。选一个用即可——要么拿 tasksource 自己重铸（FlexDM / Lev 路线），要么直接用 tasksource-jev 的现成格式；同时当两个独立来源用会造成隐性重复。
:::

### 1.2 上游公开数据集（需自行包装成 state + 问题 + 选项 + 答案）

**choice（多选一）**

| 数据集 | 规模 | License | 内容 | 出自 |
| --- | --- | --- | --- | --- |
| [banking77](https://huggingface.co/datasets/legacy-datasets/banking77) | 77 类 | CC BY 4.0 | 银行客服意图 | Kev v7 |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | 4 类 | ⚠️ 未声明 | 新闻分类 | Kev v7 |
| [TREC](https://huggingface.co/datasets/CogComp/trec) | 6 类 | ⚠️ 未声明 | 问句类型 | Kev v7 |
| [DBpedia-14](https://huggingface.co/datasets/fancyzhx/dbpedia_14) | 14 类 | CC BY-SA 3.0（传染） | 维基百科主题 | Kev v7 |
| [MultiNLI](https://huggingface.co/datasets/nyu-mll/multi_nli) | 3 类 | ⚠️ 混合（CC BY / CC BY-SA / MIT） | 自然语言推理 | Kev v7 |
| [SNLI](https://huggingface.co/datasets/stanfordnlp/snli) | 3 类 | CC BY-SA 4.0（传染） | 自然语言推理 | Kev 27B（share-alike） |
| [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb) | 2 类 | ⚠️ IMDb 条款（研究向） | 影评情感 | Kev v7 |
| [Amazon polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) | 2 类 | Apache-2.0 | 评论情感，长评论可当 state | — |
| [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) | 150 意图 + OOS | CC BY 3.0 | 自带 out-of-scope = 弃权样例 | — |
| [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) | 60 意图 × 51 locale | CC BY 4.0 | 路由型决策（**含 zh-CN / zh-TW**） | — |
| [tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) | 多子任务 | ⚠️ 未声明 | 立场 / 情感 / 冒犯（⚠️ offensive 子任务禁用，见 §3） | — |
| [SST-5](https://huggingface.co/datasets/SetFit/sst5) | 5 级 | 🚫 卡片无 license（Leanmcp 因此连原句都不发布） | 情感五级（有序，可当 score） | Kev v7 |
| [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) | 5 级 | ⚠️ Yelp 条款（研究向） | 评论星级（有序，可当 score） | Kev v7 |
| [Amazon Reviews Multi](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) | 5 级 | Apache-2.0 | 电商评论星级（有序，可当 score；父集 6 语） | Kev v7 |
| [ANLI](https://huggingface.co/datasets/facebook/anli) | 3 类 | 🚫 **CC BY-NC 4.0** | 对抗 NLI，难样本多（不可商用） | — |
| [WANLI](https://huggingface.co/datasets/alisawuffles/WANLI) | 3 类 | CC BY 4.0 | NLI，标注分歧可留软目标 | — |
| 多选阅读理解：[RACE](https://huggingface.co/datasets/ehovy/race) · [DREAM](https://huggingface.co/datasets/dataset-org/dream) · [CosmosQA](https://huggingface.co/datasets/allenai/cosmos_qa) · [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) · [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) · [QASC](https://huggingface.co/datasets/allenai/qasc) · [MathQA](https://huggingface.co/datasets/allenai/math_qa) · [SocialIQA](https://huggingface.co/datasets/allenai/social_i_qa) | 4–5 选项 | ⚠️ RACE / DREAM / OpenBookQA / SocialIQA 未声明或研究向；CosmosQA / QASC CC BY 4.0；CommonsenseQA MIT；MathQA Apache-2.0 | passage 当 state | — |
| 工具路由：[xLAM-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) · [Hermes-FC-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) · [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) · [Glaive-FC-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | — | CC BY 4.0 · Apache-2.0 · Apache-2.0 · Apache-2.0 | 函数调用选择（xLAM gated=auto；ToolACE 含中文） | — |
| agent 操作：[Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web) · [WebLINX](https://huggingface.co/datasets/McGill-NLP/weblinx) | — | CC BY 4.0 · 🚫 CC BY-NC-SA 4.0 | 页面当 state、候选动作当选项（WebLINX 不可商用） | — |

**noul（是 / 否 / 不确定）**

| 数据集 | 规模 | License | 内容 | 出自 |
| --- | --- | --- | --- | --- |
| [BoolQ](https://huggingface.co/datasets/google/boolq) | 是/否 | CC BY-SA 3.0（传染） | passage 是否题 | Kev v7 |
| [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) | 约 1/3 不可答 | CC BY-SA 4.0（传染） | 现成的弃权 / unknown 样例 | — |
| [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) | yes/no/**maybe** | MIT | maybe 自带不确定性 → 软目标 | — |
| [FEVER](https://huggingface.co/datasets/fever/fever) | 3 档 | ⚠️ 混合（CC BY-SA / GPL） | SUPPORTS/REFUTES/NEI，证据当 state | — |
| [SciFact](https://huggingface.co/datasets/bigbio/scifact) | 小规模 | 🚫 **CC BY-NC 2.0** | 事实核查补充（不可商用） | — |

**score（有序量表）**

| 数据集 | 规模 | License | 内容 | 出自 |
| --- | --- | --- | --- | --- |
| [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) | 1–10 分多维 | MIT | 现成 score 题 + 软分布 | — |
| [GLUE](https://huggingface.co/datasets/nyu-mll/glue)（stsb 配置） | 0–5 分桶 | ⚠️ 逐子集不同 | 相似度 → 有序等级，教"分桶边界" | — |
| [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) | 属性 0–4 分 | CC BY 4.0 | 评级维度 | [Jebadiah](../02-training/open-source/supervised/jebadiah.md) |

**偏好与软标签（校准的黄金数据）**

| 数据集 | 规模 | License | 内容 | 出自 |
| --- | --- | --- | --- | --- |
| [Arena 偏好 100k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-100k) | 10 万对 | ⚠️ 未声明（gated） | 真人偏好，多语混合（英语为主），标签噪声 = 天然软目标 | — |
| [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) | 百万对话 | ⚠️ 未声明（gated=auto，条款研究向） | 真实对话，多语混合带语言字段 | — |

**长 state 与专项原料**

| 数据集 | License | 内容 | 出自 |
| --- | --- | --- | --- |
| [CFPB 金融投诉叙述](https://huggingface.co/datasets/davidheineman/consumer-finance-complaints-large) | Apache-2.0（美国政府作品，公有领域） | 长文档，最长约 7k token | Kev documents-v1 |
| [CommitPackFT](https://huggingface.co/datasets/bigcode/commitpackft) · [CodeReviewer](https://zenodo.org/records/6900648) · [FlakeFlagger](https://zenodo.org/records/4450723) · [Aegis 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) | MIT · CC BY 4.0 · CC BY 4.0 · CC BY 4.0 | 代码评审 / 缺陷 / 安全 | Kev devtools-v1 |
| [ARC](https://huggingface.co/datasets/allenai/ai2_arc) · [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) · [Natural Questions](https://huggingface.co/datasets/sentence-transformers/natural-questions) | CC BY-SA 4.0（传染）· CC BY-SA 4.0（传染）· ⚠️ 未声明 | 科学 / 多跳 QA | Kev 27B |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [MMLU auxiliary_train](https://huggingface.co/datasets/cais/mmlu) · [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) · [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) · [WinoGrande](https://huggingface.co/datasets/allenai/winogrande) | MIT · MIT · Apache-2.0 · ⚠️ 未声明 · ⚠️ 未声明 | 数值 / 常识 / 医学（MMLU 只用 aux） | [THX-02](../02-training/open-source/distilled/thx02.md) |
| [SummEval](https://github.com/Yale-LILY/SummEval)（GitHub） | ⚠️ 查仓库 | 摘要质量评价 | [Jebadiah](../02-training/open-source/supervised/jebadiah.md) |

### 1.3 评测资源（不是训练数据）

| 资源 | 规模 | License | 内容 | 出自 |
| --- | --- | --- | --- | --- |
| [Decision Index 引擎](https://github.com/apolinario/decision-index) · [榜单](https://huggingface.co/spaces/multimodalart/jev-decision-index) | 冻结题集 | ⚠️ 查仓库 | 统一决策接口 + 打分脚本，阶段 0 锁测试集的现成方案 | 社区榜单 |
| [四轴 JevBench 榜单 CSV](https://huggingface.co/datasets/benchmarkheaven/jevbench) | v1.6.1 | CC BY 4.0 | 榜单数据 + source_sha256；231 道公开题在 [fstandhartinger/jevbench](https://github.com/fstandhartinger/jevbench)（GitHub） | Benchmark Heaven（本站 Karpo / H2O 引用的那套） |
| [JevBench（metamorphic）](https://huggingface.co/datasets/JevBench/jevbench) | 240 cases / 2,240 题 | Apache-2.0 | 校准一致性测试，21+4 个模型全量逐题答案（详见 §2.6）；英文题 + 改写库含中文翻译 | JevBench org |
| [Leanmcp/jevbench](https://huggingface.co/datasets/Leanmcp/jevbench) | 24,799 条决策 | 逐源标注（代码 MIT） | 第三方开放评测：cases + 三系统全量预测（详见 §2.7） | Leanmcp |
| [shgao/rsi-jev-benchmarks](https://huggingface.co/datasets/shgao/rsi-jev-benchmarks) | 各版本全量 | MIT | RSI-Jev 完整 Decision Index 运行记录 | [RSI-Jev](../02-training/open-source/rlcd/rsi-jev.md) 作者 |
| [Sieve 结果集](https://huggingface.co/datasets/sthanika-ai/Sieve-31B-v4-decision-index-results) · [FlexDM 结果集](https://huggingface.co/datasets/1000luca/FlexDM-decision-index)（[v2.1](https://huggingface.co/datasets/1000luca/FlexDM-LoRA-v2.1-decision-index)） | — | ⚠️ 查模型卡 | 参照分数 | [Sieve](../02-training/open-source/calibrated/sieve-31b-v4.md) · [FlexDM](../02-training/open-source/calibrated/flexdm.md) |

## 2. 重点数据集详情

### 2.1 typed-decisions（Laya 的微调集，Apache-2.0）

一条 unstructured state 配**五道类型化问题**一次作答，每个答案都是概率分布；schema 跟随 System One 原语（`noul` / `choice` / `score`），可对接任何同形 API。

- **行业分布（4 域，按目录切分）**：客服（customer_service）· 发票处理（invoice_processing）· 安全事件（security_incidents）· agent 轨迹可观测（agent_trace_observability）
- **规模与切分**：合计 1,200 样本 / 6,000 决策；`test` split 400 cases / 2,000 决策，`train` 800 cases / 4,000 决策，另有 `all` 合集
- **自带 leaderboard**：zero-shot 表与微调表分开排名（Accuracy / KL / Brier / ECE / 延迟 / 价格），训练前可先看参照线
- **使用注意**：合成数据；test split 若用作你的评测集，就不要再入训练

### 2.2 Open-Jev（唯一含中文的现成语料，CC0）

ModelScope 上的 12 个冻结 config，把「state + 问题」变成类型化决策：是/否概率、选项分布、独立标签概率或离散数值 / 序数决策。受控合成任务为主，独立实现、非 TypeSafe 官方数据。

- **切分（每个 config 都带五份）**：train / calibration / validation / test / ood——与本站[训练计划](./overview.md)的四分纪律几乎一一对应（calibration 只准做温度拟合，validation 用于模型选择，test / ood 标签公开但用于开发必须对外声明）
- **规模（决策行数）**：综合 config `release-v2-redistributable` 共 113,568 条（train 79,116 / calibration 4,672 / val 3,723 / test 10,356 / ood 15,701）；`browser-drone-expansion-v1` 共 160,797 条（**包含** release-v2，两者不能相加）；10 个独立 control config 合计约 24.6 万条——全库约 41 万条
- **业务域分布**：客服路由与分诊、邮件收发室分派、邮件 / 电话 / 金额抽取（候选生成与类型化选择分离）、引用判定（supported / contradicted / insufficient——天然的三档 noul + 软边界）、实体对齐、上下文保持、广告段识别、静默失败检测、检索控制、浏览器与无人机控制，以及几何绘画概率、贪吃蛇 / 井字棋 / 跑酷 / ViZDoom 数值轨迹
- **字段语义**：`target` 是 float64 **软目标列表**；只允许用 `state` / `question` / `kind` / `options` 做模型输入；`metadata_json` 含特权教师 / 控制标签，**绝不可作为模型输入**
- **License**：生成记录 CC0-1.0（覆盖其生成内容，不含上游文字与外部素材）；源代码 MIT；个别客服任务的问题描述源自 TypeSafe 文档且许可未验证
- **使用注意**：config 之间有重叠，别把条数相加当唯一样本数；每个 config 内部已做 group 跨切分隔离；分布 / 二值 / 多标签 / 序数目标的语义不同，别把所有行压成单分类准确率

### 2.3 tasksource-jev-typed-decisions（社区最大软目标语料）

数百个精选 tasksource 任务重排成的 typed decisions：分类、多选、有序评分、概率与视觉推理；目标来自源标注或其确定性变换（示例源：`super_glue/copa`）。

| 配置 | 训练规模 | 内容 |
| --- | --- | --- |
| `default` | 999,832 | 主推文本训练混配（含 val / test 各 15k） |
| `full` | 2,550,012 | 更大文本池（逐源封顶） |
| `filtered-full` | 1,305,478 | 过滤后的历史快照（仅训练） |
| `extraction` | 584,912 | span 抽取（Clairic 式字段 + null） |
| `vision` | 722,314 | 图像 + 文本选项的多模态决策（约 237GB） |

- **字段语义**：`target` 是与 `options` 对齐的**软目标分布**（保留标注者分歧、等级间插值）；`group_id` 把相关题标成组，**可直接拼成多问题请求**（对应 Jev 式 joint 读法）；`license` / `license_use` 逐行记录源许可——**商用筛选直接按这两列过滤**
- **构建纪律**（README 构建章节）：任务标签标准化 + 补任务特定问题；**确定性选项排列** + 低频文本变体（即排列增强）；相关决策打包共享 state；**类别再平衡**——多数标签每行最多配 3 行其它标签（>0.5 记 yes），防止"永远答常见标签"的作弊，程序生成题每个标签压在 60% 以下
- **与 tasksource 的关系**：它是 tasksource 任务集合（Sileo, LREC-COLING 2024）的决策格式投影，同一作者维护；程序生成部分用 Reasoning Core 生成（Sileo et al. 2026），发表成果需同时引用两篇
- **使用注意**：尽量保留原生切分，按 group 的 holdout 与重叠排除逐源记录在案；但官方声明**不保证跨数据集与基准零污染**——Mind2Web 文本任务用的是派生 holdout 而非官方测试集，与 Decision Index 私有评测行的对齐**未经验证**；原生标注噪声与主观判断保留——正好适合"软目标"训练路线

### 2.4 Kev 冻结套件 decision-v7

12,576 条 = 10 个公开源 × 1,000（保留原生标签，源清单与各自 License 见 §1.2 choice 表）+ 896 条生成策略最小对 + 1,680 条规则样例（规则事先写好、答案由代码决定，零噪声）。

- **配套微调集**：documents-v1（CFPB 长文）、devtools-v1（代码 / 安全）、日期算术与缺失证据生成集
- **使用注意**：仓库 `evals/` 下其它套件是评测用，勿入训练；eval-only 源黑名单见 §3

### 2.5 四轴 JevBench 的 231 道公开题（Benchmark Heaven）

| 切面 | 分布（实测自 [nirnaya repack](https://huggingface.co/datasets/kshitijthakkar/nirnaya-jevbench-public-eval-v1)，MIT） |
| --- | --- |
| 难度分层 | easy 48 / original 72 / **hard 111** |
| 题型 | choice 139 / noul 74 / score 18 |

- **权威来源**：[fstandhartinger/jevbench](https://github.com/fstandhartinger/jevbench) 的 `datasets/public/` 三个 jsonl（协议冻结 `jevbench::v1.2`，逐文件 SHA-256）
- **使用注意**：公开题只占官方评测的一部分，sealed 题不公开；要上榜就整组避开（§3）

### 2.6 metamorphic coherence 版 JevBench（Apache-2.0 全开放）

考"问题侧变动（改写 / 取反 / 逻辑组合 / 换选项集）后概率是否保持相干"，50 条 metamorphic 关系、5 个维度；**不需要 gold 也能评分**，gold 只服务旁边附报的准确率。

- **行业分布（12 域 × 20 cases，实测自 questions.jsonl）**：客服 240 · 内容审核 240 · 安全运营 205 · 电商退货 194 · 财务运营 190 · 法律合同 175 · IT 事件 172 · 物流 170 · agent 日志 169 · HR 招聘 165 · 医疗行政 160 · 教育评分 160
- **题型分布**：noul 1,341 / choice 615 / score 284；**302 题 gold=unknown**（答案不在文本里，天然考弃权）
- **改写库**：823 条自然改写（同义改写 / 选项描述 / 中文翻译 / 否定句）
- **最值钱的部分**：21 个开源模型 + 4 个参考模型的**逐题完整答案**（`results/jevbench-240/*.json.gz`，含 Nimble、Jebadiah、Decider）——现成的蒸馏教师输出
- **使用注意**：题目入训练就废了自己的相干性评测；用作蒸馏源时注意这些模型可能也在你的评测集上跑过

### 2.7 Leanmcp/jevbench（第三方开放评测）

Cases 从公开数据集构建（banking77、MedMCQA、MedQA-USMLE、Aegis 2.0、ATBench500、越狱分类、ScienceQA、VQA-RAD 等切片），每行带源版本与逐源 license；含 **24,799 条决策**：jev-1.13.0（闭源托管）、djev-0.1（DiffusionGemma 26B-A4B）、laya-421m-en 三个系统的全量概率输出 + 配对 bootstrap 分析。

- **使用注意**：SST-5 源无 license，其 cases 只发布 `state_hash` 不含原句；预测文件不含源文本，做蒸馏要自己回填 state

## 3. 禁入训练黑名单

这些是 Kev / Clef / H2O 的评测探针与榜单测试资产——Kev 的训练函数遇到会**直接报错**。把整张表抄进你自己的污染筛查（精确字符串 + 8-gram Jaccard + 包含度，做法见 [Kev](../02-training/open-source/supervised/kev.md)）：

| 禁源 | 原因 |
| --- | --- |
| MMLU（本体；auxiliary_train 例外，见 §1.2） | Kev 永久知识探针 |
| emotion（[dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)） | Kev eval-only |
| tweet_eval 的 offensive 子任务（其余子任务可用） | Kev 探针 tweet_offensive 同族 |
| QNLI、PAWS | Kev 校准切分成员 |
| SciQ（[allenai/sciq](https://huggingface.co/datasets/allenai/sciq)） | Kev 校准切分成员 |
| When2Call（[nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call)） | Kev / Clef / H2O eval-only |
| JevBench 系公开题（四轴 231 题、metamorphic 2,240 题） | 上榜纪律——StartLux 就显式把 DI 测试集与 JevBench 同组记录排除出训练 |
| Decision Index 冻结测试集、Kev 各 eval 套件 | 榜单与评测纪律本身 |

## 4. 确认不可下载（别浪费时间找）

| 数据 | 状态 |
| --- | --- |
| OmniJev 约 27 万条决策记录 | 官方注明**未公开下载** |
| Sieve Stage 2 的 train / temp_fit / ckpt_dev | 只发布 SHA-256 清单，文件不随模型提供 |
| Clef 内部合成数据 | 规模都未公开 |
| Karpo 训练数据 | 原文与模型卡均未说明 |
| Kev 27B 的 145,840 条语料 | 数据本体不公开，只有 [manifest.json](https://github.com/jaredpalmer/kev/blob/main/evals/sft-v2-r22/manifest.json) 清单 |
| Nimble 的 2,676 条对比对 | [仓库](https://github.com/bespokelabsai/nimble)只有方法与代码，数据文件未随发布——方法可学，数据要自己造 |
| 四轴 JevBench 的 sealed cases | 公开的只有 231 道；官方跑分用的 sealed 题（ImageJevBench box track 546 道）不公开 |

## 5. 起步用法（对应[阶段 2](./overview.md#阶段-2rlcd-数据构造)）

1. **先用 typed-decisions 跑通管线**：6,000 条决策正好是 Laya 2×T4 notebook 的量级，一天内走完"包装 → 训练 → 校准"全流程（4 个业务域，见 §2.1）
2. **再用 Open-Jev 扩量**：接 ms-swift 的 decision 任务，格式现成（CC0 最省心）；要更大规模就上 tasksource-jev-typed-decisions（§2.3，100 万软目标，按 `license_use` 列筛）
3. **要多样性就抄 Kev 配比**：decision-v7 + §1.2 的上游源重新采样（每源 1,000 条保留原生标签）
4. **决定性细节靠自造**：对比对、规则样例没有现成包，按[六种手法](../02-training/open-source/overview.md#决策数据怎么造)自己生成
5. **四种题型配平**：score 从 §1.2 score 组改造（UltraFeedback / STSB），弃权样例从 SQuAD 2.0 / CLINC 的 OOS 标签改造
6. **切四分、做污染筛查**：训练 / 开发 / 校准 / 测试按来源隔离；训练前按 §3 黑名单做一次字符串 + n-gram 重叠筛查
7. **商用前过 License**：🚫（ANLI / WebLINX / SciFact）直接剔除，⚠️ 未声明源替换成有明确许可的同类源；CC BY-SA 源（SNLI / BoolQ / ARC / HotpotQA 等）可商用但衍生数据集须同方式共享
