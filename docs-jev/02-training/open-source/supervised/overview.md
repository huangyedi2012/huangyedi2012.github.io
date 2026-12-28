---
sidebar_position: 1
title: 监督微调路线综述
description: 纯交叉熵 + 温度校准的七份开源配方对照——Kev、Strands、Nimble、Jebadiah、H2O Lightning、AutoJev、OpenJev，共性经验与起步建议
keywords: [监督微调, 交叉熵, 温度校准, Kev, Strands, Nimble, Jebadiah, H2O Lightning, AutoJev, OpenJev]
---

# 监督微调路线综述

最简单的路线：answer-only 标签上做交叉熵，训练完按题型拟合温度。六个方案各有分工（侧边栏按榜单排名排序，入门可直接从 Kev 看起）：

| 方案 | 基座 | 特点 | 适合 |
| --- | --- | --- | --- |
| [Kev](./kev.md) | 0.8B–27B 全家桶 | LoRA + pointer head + 温度校准，训练到部署全流程开源，Apache-2.0 | **最容易动手，推荐起步** |
| [Strands Decider v2](./strands-decider-v2.md) | Gemma 4 | 17.5M 样本 answer-only CE，LoRA 适配每个 routed expert，3-seed 权重平均 + 温度校准 | 大数据 + 稳定复现 |
| [Nimble](./nimble.md) | — | 对比式数据构造：2,676 对只差一个关键事实的样本 + 小数据 LoRA + 温度拟合 | 数据稀缺时学它的数据构造 |
| [Jebadiah](./jebadiah.md) | Qwen3.8 chat | LoRA r16 + label-CE（Score 用 ordinal kernel）；公开合成数据的负结果与 teacher bake-off | 避坑指南 |
| [AutoJev-27B](./autojev.md) | Qwen3.8-27B | 自主 agent 完成研究→数据→训练→评测→部署全流程，84.6% 超 Jev 官方 82.8% | 看自动化训练的天花板 |
| [OpenJev](./openjev.md) | Qwen3.8-27B LoRA | Jev 发布 5 天后训出、会读截图，84.1% vs Jev 85.3%，CC BY-NC 4.0 | 极速复现参考 |
| [H2O Lightning](./h2o-lightning.md) | Qwen3.8-27B / Gemma-4-31B / Qwen3.5-4B 等五尺寸 | Cygnet 单 token label 读出 + two-way 双向；训练细节少但校准工程披露最完整（残差校准头、commit floor）；0.4.1 榜单 27B =5；4b Apache-2.0 | 学校准工程、要 27B 级准确率 |

三条共性经验：**chat 版基座起步**（各路消融一致 +2~6 分）；**温度校准不是可选项**；**小模型 + 好数据不输大模型**——Nimble 用两千多对精心构造的样本就能打。
