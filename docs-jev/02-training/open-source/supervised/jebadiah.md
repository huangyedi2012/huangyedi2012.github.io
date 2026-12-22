---
slug: /open-source/jebadiah
sidebar_position: 3
title: Jebadiah
description: AINode 的 Jebadiah：chat 基座 + LoRA r16 + label-CE（Score 用 ordinal kernel），按题型温度校准；公开合成数据的负结果和 teacher bake-off 很有参考价值
keywords: [Jebadiah, AINode, LoRA, ordinal kernel, 温度校准, 合成数据负结果, teacher bake-off]
---

# Jebadiah

> **开发方 · Jason Brashear / Frontier Infra**：德州 Austin 的资深工程师（Titanium Computing CTO，三十年生产系统经验）的个人开源计划——权重经非营利组织 Frontier Infra（frontierinfra.org）发布，训练与服务都跑在自己的 AINode 本地 AI 平台上，口号是 "Made in Texas"。

AINode（getainode）的开源 System One 决策模型，27B / 9B / 4B 三个尺寸（代码 Apache-2.0，权重全公开，含 GGUF/MLX 量化版）。训练记录详尽，**负结果也公开**，这点很少见。

| 项目 | 内容 |
| --- | --- |
| 基座 | jebadiah-27b：Qwen3.8-27B **chat**；9b/4b-v2：Qwen3.5-9B/4B chat（thinking off） |
| 数据 | v1 pool 全部为 license-checked 公开来源：typed-decisions、Kev v7 源（BoolQ、MNLI、DBpedia14 等）、HelpSteer2、SummEval |
| 损失 | 答案位置 label logits 上的 CE；Score 题向人类标签的 **ordinal kernel** 训练（相邻等级 0.2 权重） |
| 校准 | 按 family hash 切 5% 校准切片，每题型拟合一个温度 |
| 结果 | 27B headline **78.95**；DI 0.4.1 Full 64.4（并列 rank 5） |
| 榜单 | 27B v2.1 **=11** · Full 64.40 / Public 60.46 |

## 配方要点

- **Prompt contract**：AINode decide prompt 的逐字复制（hash-pinned 到具体 commit），训练/评测/服务字节级一致；选项为 single-token labels（A, B, C…，最多 68 个）；
- **LoRA rank 16 / α 32 / dropout 0.05**，作用所有线性投影；可训练参数 32.5M（4B）/ 43.3M（9B）/ 116.7M（27B）；1 epoch，lr 1e-4，cosine，30 warmup，micro-batch 8，bf16，seed 17；27B 单张 H200 训练 **167 分钟**；
- **chat checkpoint 起点优于 base**：4B +2.15 headline、9B +0.64（与 Lev 的结论一致）。

## 校准案例

27B 的 score 温度事后重拟合 1.14→0.76 后：question-weighted ECE 0.081→0.072、NLL 0.523→0.514。9B/4B v2 同规则：score 温度 1.22/1.20→0.83，score ECE 0.119→0.079（9B）。**温度不改变 argmax，准确率不变**。

## 值得记住的负结果

- **自建合成池让 9B 变差**：14,714 题合成数据是负收益；五分之一合成 choice 题（无合成 yes/no）对 4B 才略有帮助；
- **开源 teacher 标签比 frontier 模型低 12–13 个点**（teacher bake-off）；
- 加入人类评分数据后，9B HelpSteer2 Decision Score **−21.4 → 11.9**，该处校准误差 0.39→0.045——评分类任务靠合成数据救不回来。

## 其他

- JevBench v1.4.2（231 公开题）：27B 准确率 0.866（与 Jev 1.13.0 榜单持平）、hard-tier ECE 0.113；
- 稳定性：植入随机 id 噪声后保持 96–100% 选择；量化一致性好（27B GGUF Q8_0 260/260）。

## 原文

- [jebadiah 仓库](https://github.com/getainode/jebadiah)
