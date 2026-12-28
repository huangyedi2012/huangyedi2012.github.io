---
slug: /open-source/autotrust-decider-mini-9b
sidebar_position: 4
title: AutoTrust JEV 家族（JEV-9B → Decider-Pro-27B）
description: AutoTrust 的 JEV 蒸馏家族：同一套 Blocks of Experts 配方（冻结骨干 + 24-slot 决策头 + KL + 0.5×RPS）从 JEV-9B 到 AutoTrust-Decider-Pro-27B（原 JEV-27B）；9B 40.2M 可训练、B200 3 小时，27B Pro 108.9M、HumanEval 78.0% 不变，Apache-2.0
keywords: [JEV-9B, JEV-27B, AutoTrust-Decider-Pro-27B, AutoTrust, 蒸馏, KL 散度, RPS, Blocks of Experts, 决策头, verbalizer, Qwen3.5-9B, Qwen3.8-27B]
---

# AutoTrust JEV 家族（JEV-9B → Decider-Pro-27B）

> **开发方 · AutoTrust AI Lab**：Hugging Face 上专注 System One 决策模型的开源组织（3,000+ 关注者），沿 **JEV-9B → JEV-27B → JEV-27B v1.1 → JEV-35B** 一路迭代；全部 Apache-2.0。

AutoTrust 的蒸馏方案：把闭源 **Jev 1.13 的完整输出分布**当老师，用同一套 **Blocks of Experts（BoE）** 配方在不同骨干上落地。本页覆盖家族两代主力：**JEV-9B**（即 AutoTrust-Decider-Mini-9B）与它的后继 **AutoTrust-Decider-Pro-27B**——后者就是原 `autotrust/JEV-27B`（仓库已改名，HF 旧链接仍可跳转）。

## 家族速览：两代是同一配方，不是同一架构

| 项目 | JEV-9B（Mini-9B） | **Decider-Pro-27B**（原 JEV-27B） |
| --- | --- | --- |
| 基座（冻结） | Qwen3.5-9B | Qwen3.8-27B **文本塔**（视觉塔与 MTP 头被丢弃，权重与发布版逐位一致） |
| System 1 块 | LoRA r16/α32 + 24-slot fp32 决策头，**40.2M（0.5%）** | 同结构，**108.9M（0.4%：LoRA 108.8M + 头 123k）**，1×B200 ≈ 9.2 小时 |
| System 2 块 | 原 `lm_head` 不训练 | 原 `lm_head` 不训练（HumanEval 78.0% 前后逐字节一致） |
| 教师 / 数据 | Jev 1.13 · `jev-distill-corpus-v3`（同一份语料） | 同左 |
| 损失 | KL(teacher‖student) + 0.5×RPS（score 题） | 同左 |
| 与老师保真 | KL 0.0210 · noul AUROC 0.996 | **KL 0.0186** · noul AUROC 0.996 |
| 上下文 / 选项 | — | 256K prompt 实测；choice **零样本 256 选项** |
| 决策接口 | `adapter_vllm`（决策头表达为 24 行 lm_head-LoRA） | 另加 `serve_decide.py`：`POST /v1/decide`；有视觉版 [JEV-27B-VL](https://huggingface.co/autotrust/JEV-27B-VL) |
| 榜单 | **=32** · Full 42.15 / Public 43.28 | **=17** · Full 57.35 / Public 53.64 |

**"架构一样吗？"——配方一样，架构不是同一份拷贝。** 相同点：System 1 块的构造完全同源（LoRA r16 打在 decoder 投影上 + 24-slot fp32 决策头从基座 `lm_head` 的 verbalizer 行初始化：false/true、0–5、A–P），损失同为 KL + 0.5×RPS，教师与语料同一份，路由方式同为按请求开关 `jev-decision` adapter。不同点有三：①骨干从 Qwen3.5-9B 换成 Qwen3.8-27B 且只取文本塔；②可训练块从 40.2M 扩到 108.9M；③27B 把"骨干零改动"做成明确卖点（加 System 1 不损 System 2），并新增 256 选项、256K 上下文、`/v1/decide` HTTP 端点与 VL 视觉版。

另外注意：榜上排 **=7 的 "AutoTrust-JEV-27B v1.1" 是另一个仓库**，不是本节的 Decider-Pro-27B——它现名 [AutoTrust-Decider-Pro-Vision-27B-v1.1](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-Vision-27B-v1.1)，见下节。

## 方法：Blocks of Experts（两代共用）

- **System 1 可训练块**：LoRA r=16/α32 + 24-slot 决策头——noul→slot 0–1、score→2–7、choice→8–23，非激活 slot 掩码，单次 prefill 无解码。决策头从基座自己的 `lm_head` 行初始化，**第 0 步就等于基座的零样本受限分布**（27B 实测与理论差 |Δp| < 1e-5）：没见过任何标签时 choice 一致率已有 58%、noul AUROC 0.88，蒸馏后才到 90% / 0.996——预训练做了大部分工作，蒸馏只做锐化；
- **System 2 块**：原 `lm_head` 不训练。9B 的教训是合并会伤生成（合并骨干 HumanEval 70.7%→61.6%，降 9 个点，而散文困惑度几乎不动 3.15→3.30），27B 因此把两块彻底分开、按请求路由——决策时 adapter 在内存里合并，延迟不受影响；
- **损失**：$\text{KL}(\text{target} \,\|\, \text{model}) + 0.5 \times \text{RPS}$（RPS 只用于 Score）。

### 9B 的训练与校准

- 数据三路：`yuri_v3` 498,010 行（Jev 1.13 真实分布软标签，经 OpenRouter 采集）+ `openjev_v2` 94,801 行（程序化金标，CC0）+ `yuri_v1` 148,154 行占位标签（降权 ×0.05，不参与温度拟合）；30% 的 choice 样例做选项顺序置换增强；
- 训练 4,750 步 ≈ 608k rows，1×B200 约 **3 GPU 小时**；per-kind 温度在校准 split（10,954 行）上 L-BFGS 拟合：noul 1.002 / choice 0.984 / score 1.012——都 ≈1，说明**校准是跟着老师的分布一起学来的**。

### 27B Pro 的训练

同一语料、同一损失，LoRA r16 + 24-slot 头共 108.9M（骨干的 0.4%），5,000 步单 cosine 日程，1×B200 约 **9.2 小时**；验证 KL 在前 64k 行就已降到 0.058。

### v1.1：Decider-Pro-Vision-27B-v1.1（=7 的那一个）

榜上排 **=7（Full 67.95 / Public 67.32）** 的仓库现名 [AutoTrust-Decider-Pro-Vision-27B-v1.1](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-Vision-27B-v1.1)（README 标题仍叫 AutoTrust-JEV-27B v1.1）。它和上面两代不是一条骨干线：

- **底座是 vllm-sr/d3**：榜单元数据这样记，随包文件也是 d3 式发布（`decision_config.json` + `jev_format.py` / `jev_vllm_engine.py` + 独立 `lm_head.safetensors`），config 为多模态的 `Qwen3_5ForConditionalGeneration`——即 d3（26.1B，含视觉塔）加决策读出头的微调版；`NOTICE.base` / `LICENSE.base-apache-2.0` 保留上游署名；
- **卡上口径**：只支持 `choice` / yes-no、**纯文本输入**——"Vision" 命名与卡文不一致，官方未解释；自跑 Decision Index 0.3 public **67.31**（37 榜 / 140,178 请求，单卡 B300，vLLM 0.31.0，中位延迟 64.8 ms）；
- **服务细节**：`serve_vllm.sh` 打开 **StartLux 的 prefix-bidirectional 插件**（`STARTLUX_PREFIX_BIDIR=1`，训练即双向，关 prefix caching / chunked prefill），决策引擎用 `startlux-decide` 包渲染 prompt——AutoTrust、StartLux、d3 三家的组件在这一个仓库里合流。

## 结果

| 指标（jev-distill-corpus-v3 · test_set_30k，25,376 行有 Jev 1.13 分布） | JEV-9B | Decider-Pro-27B |
| --- | ---: | ---: |
| 平均 KL(target‖model) | 0.0210 | **0.0186** |
| choice 首选一致率 | 90.2%（decisive 95.4%） | 90.3%（decisive 95.8%） |
| noul AUROC / Brier | 0.996 / 0.0015 | 0.996 / **0.0013** |
| score 期望 MAE（0–5） | 0.103 | **0.098** |
| ECE（15 bins，温度后） | **0.0007** | 0.0009 |
| System 2：HumanEval pass@1 | 70.7%（=基座） | **78.0%**（前后逐字节一致） |

- **27B Pro 的三项新能力**：CLINC150 全 150 个意图当选项、零样本 89.5%（加一行描述 93.8%）；把关键句藏在 250K token 深处的 20/20 全对；`POST /v1/decide` 单决策耗时约为官方托管 API 的一半；
- **9B 的独立检验**：人工标注 benchmark 上达老师的 **90%**（0.694 vs 0.769）——**学生学得再像，也越不过老师**；
- 速度：9B 单决策中位 ≈90 ms（B200），batch 128 时 2.5 ms/决策。

:::note[蒸馏的代价]
需要大量调用闭源 API 采集分布（请自行确认服务条款）；老师升级后学生不会自动跟上；9B 对未见任务族的 KL 升到 0.234。
:::

## 原文

- [AutoTrust-Decider-Pro-27B 模型卡](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-27B)（原 `autotrust/JEV-27B`，含 Blocks of Experts 配方表与 256 选项 / 256K 上下文实测）
- [AutoTrust-Decider-Mini-9B 模型卡](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B) · 视觉版 [JEV-27B-VL](https://huggingface.co/autotrust/JEV-27B-VL) · d3 底座版 [AutoTrust-Decider-Pro-Vision-27B-v1.1](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-Vision-27B-v1.1)
- 微调插件：ms-swift 已接入 AutoTrust JEV 全系（`--model_type jev`，`distill_rps`；覆盖 JEV-9B / 27B / 27B-VL / 35B）——[Decision 最佳实践](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md)
