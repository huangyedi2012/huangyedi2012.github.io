---
slug: /open-source/thx02
sidebar_position: 5
title: THX-02：HAL-X 的五阶段蒸馏决策模型
description: HAL-X 开源的 4.5B 决策模型 THX-02：Qwen3.5 hybrid 双向骨干 + 255 码 readout + 60M think adapter，五阶段教师蒸馏（log score + 球面评分 + RPS + KL 锚，每阶段 WiSE-FT 插值）全部公式级公开；Apache-2.0，自带免费官方 API
keywords: [THX-02, HAL-X, 决策模型, 蒸馏, proper scoring rule, log score, spherical score, RPS, WiSE-FT, think adapter, TTA, System One, Decisions API]
---

# THX-02：HAL-X 的五阶段蒸馏决策模型

> **开发方 · HAL-X**：阿塞拜疆巴库的团队（"Built in Baku"），与 ModelScope 合作发布；前代 THX-01（0.3B）只是练手，THX-02 是其第二个开源模型（2026-11 发布），模型、think 适配器、runtime、server 全部 Apache-2.0。

**THX-02** 是一个 4.5B 的 typed-decision 打分模型：一条 record（state + 最多 64 个问题 + 可选图像）**单次非因果前向联合读取**，每题在自己选项集上输出概率，不生成文本。它最难得的地方是**训练过程公式级公开**——五阶段后训练的每一步数据量、损失组成、权重插值系数都写在模型卡里，是蒸馏路线里披露最完整的方案之一。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.5 hybrid 4.5B（config `qwen3_5`：32 层、hidden 2560、每 4 层 1 个 full-attention 层）+ 60M think adapter |
| 读出 | `readout.safetensors`：255 码线性 readout（≈1.3 MB），全部问题一次前向联合打分 |
| 训练 | 五阶段：27B 教师蒸馏 → 分歧蒸馏 → 推理期结构 → 学习思考 → 定向补强；每阶段 WiSE-FT 插值 λ=0.7 |
| 损失 | log score + ½ 球面评分 + score 题 RPS + 阶段起始 KL 锚（stage5 β=0.3） |
| 数据 | 公开基准 train split、MMLU aux train 等常识集、工具调用与路由数据、自建多语合成；stage5 共 231k |
| 上下文 | 训练至 32k / 请求；位置上限 262,144 |
| 结果 | **未上榜** Decision Index（官方自认全套件与私测未跑）；官方自测 0.3 六千条样本 65.06（think auto）/ 63.83（direct），视觉 72.19 |
| 接口 | 官方托管 API：`/v1/decide` + `/v1/systemone`（TypeSafe 兼容别名），免费 60 次/分/IP |
| 许可 | Apache-2.0 |

## 1. 模型结构

![THX-02 架构：record 的 state、全部问题、选项码与可选图像拼成一条 prompt，进入 Qwen3.5 hybrid 骨干（24 层线性注意力保持因果、8 层 full-attention 非因果双向、全部问题一次前向联合读取），最后 prompt token 的隐状态经 255 码线性 readout 打分、题内 softmax；think=auto 且置信低于门控时由 60M think adapter 生成 thoughts 再重读；TTA=4 把选项顺序四种排列的分布做几何平均](/img/thx02-architecture.svg)

*图：依据 HAL-X 模型卡与 `config.json`（`backbone: qwen3_5`，`Qwen3_5Model`）绘制；"full-attention 层非因果"为 ms-swift 接入实现与模型卡训练节吻合的口径。*

### 骨干：为"一次读全部问题"改造的 hybrid

- **线性注意力层 × 24（因果）**：Gated DeltaNet 风格的线性注意力保持因果扫描；hidden 2560、词表 248,320、M-RoPE 位置编码，与 Qwen3.5-4B 同规格（具体基座 checkpoint 名称官方未提及）。
- **full-attention 层 × 8（非因果）**：每 4 层 1 个，整条 prompt 双向互见——这是"单次前向联合读取一条 record 全部问题"的结构前提：state 里的 token 能看到后面所有问题与选项。
- **联合读取**：与 Jev / Clef 的多问题请求一样，1–64 个问题（choice ≤255 / noul / score）与 ≤4 张图像（像素下限 65,536、上限取训练时的 `max_pixels`）一起进 prompt，截断会破坏 readout 位置，因此记录永不截断。

### 读出与"思考"支路

- **255 码线性 readout**：在最后 prompt token 的隐状态上打分，题内 softmax——与 Kev、d3 同一路数，权重仅约 1.3 MB。
- **thinker（60M LoRA adapter）**：`think=auto` 时直读置信低于门控就生成一段 thoughts 再重读。训练思想来自阶段④：候选 thoughts 由更大的 LLM 写、THX-02 自己验证对错后筛出 10,129 条（另加 15k 多语 thoughts）训练 adapter；推理时 thinker 用 vLLM 单独服务。
- **TTA=4**：把选项顺序的四种排列各评一遍取几何平均——这是阶段③"推理期结构"的一部分，等于把选项顺序增强直接做进了推理协议。

## 2. 损失函数

官方在模型卡"How THX-02 was trained"里给出了损失组成（本节公式按标准定义写出）：

$$
\mathcal{L} = \underbrace{-\sum_k t_k \log p_k}_{\text{log score}}
+ \frac{1}{2}\,\mathcal{L}_{\text{sph}}
+ \mathbb{1}_{\text{score}}\cdot\mathcal{L}_{\text{RPS}}
+ \beta\,\mathrm{KL}(\theta \,\|\, \theta_0)
$$

- **log score**：软目标交叉熵（教师分布 $t$ 时即 KL 去常数）——所有 decision 训练的公共底座；
- **球面评分（spherical score）**：另一种 proper scoring rule，按预测分布与目标的余弦相似度打分，软目标形式为 $S_{\text{sph}}(\mathbf p,\mathbf t) = \frac{\sum_k p_k t_k}{\lVert\mathbf p\rVert_2}$（系数 ½）；
- **RPS**：仅 `score` 题的累积分布差 $\sum_k(\hat p^{(k)}-\hat t^{(k)})^2$（与 ms-swift 的 `distill_rps` 对应）；
- **KL 锚**：对阶段起始权重 $\theta_0$ 的 KL 惩罚（stage5 β=0.3），防止定向补强阶段把通用能力练崩。

每阶段结束做 **WiSE-FT 权重插值**回起点方向：

$$
\theta \leftarrow \theta_0 + \lambda\,(\theta_{\text{ft}} - \theta_0), \qquad \lambda = 0.7
$$

### 五阶段流水线（数据量全部公开）

| 阶段 | 内容 | 数据 |
| --- | --- | --- |
| ① 教师蒸馏 | 27B 教师决策模型 API 给全概率标注（85% 教师分布 + 15% 金标），LoRA r32 | 361,610 条取 165k |
| ② 分歧蒸馏 | 只留"教师对、学生错"的难例再蒸；两个蒸馏模型按任务向量 0.4/0.4 合并 | 56.6k 难例 + 锚点 ≈ 99.5k |
| ③ 推理期结构 | tta=4 选项顺序几何平均、facet 联合读取 | 协议改造，不加数据 |
| ④ 学习思考 | 大 LLM 写候选 thoughts、自验证过滤，训 60M adapter | 29,990→10,129 + 15k 多语 |
| ⑤ 定向补强 | 弱项自评分过滤 + 回放，lr 5e-5 cosine，5,256 updates | 约 700k 过滤到 161k + 70k = 231k |

数据来源覆盖公开基准 train split（明确不用测试题）、MMLU auxiliary train / MedMCQA / GSM8K / ARC / HellaSwag / WinoGrande 等、工具调用与路由数据、自建多语合成；stage5 加入沙盒执行的 Python、程序求解的逻辑/因果题、长叙事、棋局、和声、商业许可的科学/医学/数学题、9 语种票据图表与 3D 场景。与测试集做 exact + 13-gram 文本去重和图像 perceptual hash 去重。

校准方面官方的立场是：**校准来自 proper scoring rule 训练本身**（"诚实报概率是最大化评分的唯一方式"），未公布事后温度；Limitations 一节承认概率仅在训练分布上校准。

## 3. 工程优化

- **推理侧**：官方 server `thx02-serve`（PyPI 包 `thx02`，`[local]`/`[server]` extras）每 GPU 一 worker、SO_REUSEPORT、packed batching（64 请求 / 4ms）、CUDA-graph 快速路径；thinker 走 vLLM（`--max-model-len 8192`、MTP 投机 3 token、可选 fp8）。RTX PRO 6000 中位延迟 50 ms（direct）/ 79 ms（auto）；RTX 4090 BF16 129 req/s（进程内）。
- **端侧**：HF 社区 PR 提供 Apple Silicon MPS 快速路径与 GGUF 导出；Ollama 有 `HAL-X/thx-02`——注意那是**骨干-only** 社区导出，不含 readout 与 thinker（页面元数据也有错，标 "18B"）。
- **微调插件**：ms-swift 已接入（`--model_type thx02`，`distill_rps`），LoRA `all-linear` + readout 直接训练；框架侧的 `decision_config.json`（码表/温度/max_pixels）是接入封装，官方发行侧对应物是 `config.json` 的 `THXDecisionModel`（含 thinking presets τ/γ/α）。

## 评测（官方自报，口径注意）

- **Decision Index 0.3 自测**：6,018 条分层样本（官方 kit、RTX PRO 6000）**65.06**（think auto）/ 63.83（direct）；分区 Knowledge 51.4、Language 68.7、Retrieval 67.3、Tools 82.9、Arts 53.6。
- **Decision Vision Index 0.3**：**72.19**（10 个公开集 11,410 条；CV-Bench 78.8、CharXiv 78.9、InfographicVQA 94.5、KIE 92.9）。
- **思考增益**：GSM8K +25.2、ANLI +6.1、CRUXEval +5.1、GPQA Diamond +4.3；品味/识别类 −1~−3（门控会拦住思考）。
- **口径警告**：官方宣传"超越 Jev"是拿这份 6k 自测分对比别人的全套件公布分（如 Jev 57.96），表格脚注自己承认口径不同；榜单（multimodalart）上**尚未收录**——模型卡明说"full public suite and the private leaderboard tests have not been run yet"。

## 部署

```bash
# 官方托管 API（免费，60 decisions/min/IP，无需 key）
curl https://api.hal-x.ai/v1/systemone -H 'Content-Type: application/json' -d '{ ... }'
# /v1/systemone 是 /v1/decide 的 TypeSafe 兼容别名；批量 /v1/decide/batch ≤1024 条
```

- 自托管：`pip install thx02[server]` 起官方 server；权重在 Hugging Face [`HAL-X-AI/THX-02`](https://huggingface.co/HAL-X-AI/THX-02) 与 ModelScope 镜像。
- 微调：ms-swift 的 `--model_type thx02`（见[统一微调工具](../overview.md#统一微调工具ms-swift-的-decision-任务)）。

## 小结

THX-02 把"蒸馏 + proper scoring rule"这条路走到了披露最完整的一档：4.5B 的 Qwen3.5 hybrid 骨干把 full-attention 层改成双向、一次前向联合读取全部问题，255 码 readout 出概率；五阶段后训练（教师蒸馏、分歧蒸馏、推理期结构、思考 adapter、定向补强）的损失公式、数据量、合并系数全部公开，每阶段还用 WiSE-FT 拉回起点防过拟合。结构上最有特色的是把"思考"做成可插拔的 60M adapter——直读够准就零生成，不确定才写 thoughts。短板是它至今没上独立榜单，官方 65.06 是六千条自测分，与他人全套件成绩不可直接比较；部署上免费官方 API + Apache-2.0 权重的组合对原型验证非常友好。

## 原文

- 模型卡（训练五阶段、损失组成、评测表）：[HAL-X-AI/THX-02](https://huggingface.co/HAL-X-AI/THX-02) · [ModelScope 镜像](https://www.modelscope.cn/models/HAL-X/THX-02)
- 官方 API 文档：[api.hal-x.ai/docs/thx-02](https://api.hal-x.ai/docs/thx-02)（`/v1/systemone` 为 TypeSafe 兼容别名）
- 微调插件：ms-swift [`--model_type thx02`](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md)（`distill_rps`）
- 第三方介绍（含口径讨论）：[dev.to：THX-02](https://dev.to/montydrief/thx-02-a-45b-open-decision-model-that-beats-27b-models-and-the-api-is-free-233n)
