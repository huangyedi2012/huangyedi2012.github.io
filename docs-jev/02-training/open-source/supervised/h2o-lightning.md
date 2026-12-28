---
slug: /open-source/h2o-lightning
sidebar_position: 7
title: H2O Lightning：H2O.ai 的 Cygnet 读出决策家族
description: H2O.ai 开源的 H2O Lightning 决策模型家族（4b/27b/31b/e4b/bolt-74b）：Cygnet 单 token label 读出 + two-way 双向全注意力层 + 决策模型里最完整的分层校准（残差校准头、commit floor、box 置信度映射）；4b Apache-2.0，其余非商用
keywords: [H2O Lightning, H2O.ai, Cygnet, label readout, two-way, 残差校准, 温度缩放, commit floor, JevBench, Decision Index, System One, Decisions API]
---

# H2O Lightning：H2O.ai 的 Cygnet 读出决策家族

> **开发方 · H2O.ai**：老牌机器学习平台公司（H2O-3 / Driverless AI）的决策模型产品线，2026-10 发布；官方同时维护 [JevBench](https://h2o.ai/blog/2026/h2o-lightning-jevbench) 评测并在博客公开逐项数字。

**H2O Lightning** 是一个五尺寸家族（4b / 27b / 31b / e4b / bolt-74b）：record + typed question 一次前向输出每题概率，支持 `choice` / `noul` / `score` / `box` 四种问题。它的两个标签：一是**读出契约**——Cygnet 风格的单 token label 读出（prompt 以 `Answer:` 结尾，读"下一个待生成位置"）；二是**校准**——从 per-type 温度、残差流校准头到 box 置信度映射，是所有开源决策模型里披露最细的。

| 项目 | 内容 |
| --- | --- |
| 家族 | 4b（Qwen3.5-4B）· 27b（Qwen3.8-27B）· 31b（Gemma-4-31B-it）· e4b（Gemma-4-E4B-it）· bolt-74b（Nemotron-3.5-Bolt-74B-A9B MoE） |
| 训练 | 官方只写 "fine-tune"（4b 为已合并 LoRA，见 ms-swift 接入）；损失与超参**官方未提及** |
| 校准 | per-type 温度 + yes/no commit floor 0.801（4b/27b/31b）；4b 另有残差流校准头；box 置信度 sigmoid 映射 |
| 榜单 | 0.4.1（2026-12-21 快照）：27B v2.0 **69.96（=5）** / Public 70.92；31B v1.3.0 69.92（=5）；Bolt 74B 58.42（=16）；E4B 47.99（=26）；**4b 未上榜** |
| 接口 | `/v1/systemone` + `/v1/decisions`（OpenAI Decisions 形状，可用 openai SDK 调用） |
| 许可 | **4b：Apache-2.0**；27b / 31b / e4b / bolt-74b：H2O Model Non-Commercial v1.1（gated，非商用） |

## 1. 模型结构

![H2O Lightning 读出与校准：state 和一个 typed question 拼成以 Answer: 结尾的单题序列，进入 hybrid 骨干（4b 为 Qwen3.5-4B，full-attention 层双向读全 prompt，Gated DeltaNet 保持因果），取 Answer: 末 token 隐状态与固定 255×hidden label readout 相乘，26 选项内 A–Z 掩码 softmax、27–255 走 wide-label 单 token 标签；校准分三层：per-type 温度 + commit floor 0.801，4b 的 Y_FR 残差校准头取第 10/16/21/26 层出每题温度，box 置信度用 RefCOCOg 拟合的 sigmoid 映射](/img/h2o-lightning-readout.svg)

*图：依据 h2oai 各模型卡与 ms-swift 接入实现绘制。*

### 家族各尺寸

| 模型 | 基座 | 架构要点 | 255 选项 |
| --- | --- | --- | --- |
| 4b | Qwen3.5-4B | 家族中唯一 Qwen3.5 hybrid：Gated DeltaNet 线性注意力 + 视觉塔，多模态 | 是 |
| 27b | Qwen3.8-27B | 残差校准取层 21/32/43/53（4×5,120）；是否 hybrid 官方卡未说明 | 是 |
| 31b | Gemma-4-31B-it | full-attention 层 + sliding 层；two-way 时前者双向 | 是 |
| e4b | Gemma-4-E4B-it | KV-共享层单列权重文件 | 是 |
| bolt-74b | Nemotron-3.5-Bolt-74B-A9B（MoE，9B 激活） | nemotron_h hybrid：Mamba 层永远因果，8 个注意力层双向训练；专家权重 2-bit | 是 |

### 读出契约：Cygnet 单 token label

prompt 以 `Answer:` 前缀收尾，取该位置的隐状态与**固定 label readout 矩阵**相乘（4b 为 `label_rows.safetensors`，255×hidden，以 buffer 保存、**不参与训练**）；≤26 选项按 A–Z 掩码 softmax，27–255 选项走 wide-label 路径（延续 a-z 等单 token 标签）。`two-way` 读法让 full-attention 层双向看全 prompt（训练即双向），线性注意力 / Mamba 层保持因果；one-way 读法是回退项。

## 2. 损失函数

**官方未提及。** 各模型卡只写 "fine-tune"，没有公布损失公式、SFT/LoRA 划分或超参。可核对的两点旁证：

- 27b 卡描述了**训练后的权重编辑**——对 24–47 层共 48 个 `gate_proj`/`up_proj` 输入投影乘以闭式拟合的低秩 gate，说明这些层被训过；
- ms-swift 接入将 4b 视为"已合并 LoRA + 固定 readout"，其微调用 `scoring`（255 码上的 masked soft CE）——但这是框架为续训选的目标，**不能反推官方训练损失**。

数据侧：4b / 27b 卡有 "What it was trained on" 段——每条样本是 record + 一个 typed question + 分级答案，覆盖客服运营、规则政策、推理、数学、代码工具、安全、金融与图像；点名过的公开来源只有 iSarcasmEval、ContractNLI、HoVer、Amazon ESCI、ACOS-style、GSM8K 风格数值题，完整清单与规模未公布。一个值得注意的官方声明：**Decision Index 测试集的 label 分布曾被用于设定部分训练家族的 label 配比**（in-sample 声明）。

### 校准：这个家族真正的看点

$$
p_{\text{calibrated}} = p^{(1/T)}, \qquad T = T_{\text{type}} \ \text{或} \ T_{\text{per-question}}
$$

- **per-type 温度**：训练后在 held-out 上按题型拟合（不改变 argmax）；e4b 直接公布服务温度（score 2.84/1.24 等）。
- **yes/no commit floor 0.801**：4b / 27b / 31b 上，两题概率低于 floor 时按规则收敛（e4b / bolt 为 0，即不用）。
- **残差校准头（4b / 27b）**：不止一个标量——4b 的 `residual`(Y_FR) 头用答案自身特征 + 第 10/16/21/26 层残差流（4×2,560，最后 prompt token）出**每题**温度；27b 用三头（残差层 21/32/43/53 的 Y_FR、12 特征线性头 L_F、温度头），并做了**预注册 held-out 检验**（482 任务 / 12,050 答案：整体 NLL / Brier 改善，0.70–0.85 置信带内变差）。
- **box 置信度**：4b 用 RefCOCOg 上拟合的 sigmoid 映射（a=0.7165, b=2.1989，held-out NLL 0.338）；31b 试过拟合映射反而更差，直接用读出概率。
- 官方口径的自检：4b 在 Decision Index text 140,178 行上 ECE 0.023（pooled，in-sample）、vision ECE 0.040；31b 的常数在 SuperGPQA 上把校准误差从 0.219 降到 0.100。

## 3. 工程优化

- **two-way 推理**：官方维护 [`h2oai/vllm`](https://github.com/h2oai/vllm) fork（per-request attention）实现全注意力层的双向读；**stock vLLM 只能 one-way 回退**（模型卡明示 WARNING，且两种读法成绩有差）。bolt-74b 额外用 2-bit 专家内核（b12x）。
- **API**：自托管 shim + vLLM 暴露双端点——`/v1/systemone`（别名 `/api/alpha/decisions`）与 `/v1/decisions`（OpenAI Decisions 形状，`client.decisions.create` 可直接调）；请求模式 `jevbench` / `decision_index` / `aa`（aa 含 "I don't know" 规则，27b/31b 另有 adaptive reasoning 路由思考）。
- **微调插件**：ms-swift 已接入 4b（`--model_type h2o`，`scoring`；readout 固定不训练、单题单序列、双向默认跟随 `serve_config.json`）——见[统一微调工具](../overview.md#统一微调工具ms-swift-的-decision-任务)。

## 评测（官方自报 + 榜单）

| 模型 | Decision Index 0.4.1（榜单口径） | 官方自报 |
| --- | --- | --- |
| 27b v2.0 | Full **69.96（=5）** / Public 70.92 | DI 0.3 public text 70.92（raw 78.25）/ vision 76.79；JevBench 218/231（aa 226） |
| 31b v1.3.0 | Full 69.92（=5） | 卡自读 DI 0.3 text 70.05→70.25；JevBench 216/231；FinDecisionMark 89.0（并列第一） |
| bolt-74b v1.1 | Full 58.42（=16） | JevBench 218/231；DI 0.3 text 65.51 / vision 68.96；校准误差 0.0416 |
| e4b v1.0.1 | Full 47.99（=26） | 卡自报 DI 0.3 text **59.37** / vision 59.83——与榜单 47.99 差距明显，官方未解释 |
| 4b | **未上榜** | DI 0.3 public text 63.91 / vision 69.98（自认 in-sample 校准）；JevBench 207/231；博客自报 v1.1 JevBench Composite 72.5（#1 of 104）、$0.021/千次决策 |

注意榜单上另有同名干扰：`h2o-lightning-e4b` 才是 Gemma 底座的 E4B；**4b（Qwen3.5 底座、Apache-2.0）不在榜单那几行里**，两者是不同模型。

## 部署

```bash
# 自托管（需 h2oai/vllm fork 才有 two-way；stock vLLM 退 one-way）
pip install h2oai/vllm 相关依赖后按模型卡 shim 启动
# 双端点：POST /v1/systemone（Jev 形状）、POST /v1/decisions（OpenAI Decisions 形状）
```

- 权重：4b 开放下载（[h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b)，另有 Nemotron 底座变体）；27b / 31b / e4b / bolt-74b 为 gated 非商用许可。
- 微调：ms-swift `--model_type h2o`（4b）。

## 小结

H2O Lightning 是"大厂产品线"式做法的代表：Cygnet 单 token label 读出 + two-way 双向全注意力层 + 255 码 wide-label 兜底，五个尺寸五种底座（含一个 2-bit 专家的 74B MoE）；训练细节披露很少（只有 "fine-tune" 和部分数据来源），但**校准工程披露得最完整**——per-type 温度、残差流校准头、预注册 held-out 检验、box 置信度映射逐层展开，还诚实声明了用榜单 label 分布配比训练数据的 in-sample 事实。选型上：要可商用权重就只有 4b（Apache-2.0，未上榜但官方自报 DI 0.3 public 63.91）；27b / 31b 榜上并列 =5，但权重非商用且 two-way 依赖 H2O 的 vLLM fork。

## 原文

- 模型卡：[h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b) · [27b](https://huggingface.co/h2oai/h2o-lightning-27b) · [31b](https://huggingface.co/h2oai/h2o-lightning-31b) · [e4b](https://huggingface.co/h2oai/h2o-lightning-e4b) · [bolt-74b](https://huggingface.co/h2oai/h2o-lightning-bolt-74b)
- 官方博客：[发布会（JevBench）](https://h2o.ai/blog/2026/h2o-lightning-jevbench) · [meetup 总结](https://h2o.ai/blog/2026/decision-models-h2o-lightning-meetup) · [新闻稿](https://h2o.ai/company/press-media/2026/h2o-lightning-4b-ranks-first-on-jevbench) · [基准页](https://h2oai.github.io/benchmarks)
- 推理 fork：[h2oai/vllm](https://github.com/h2oai/vllm) · 微调插件：ms-swift [`--model_type h2o`](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md)
