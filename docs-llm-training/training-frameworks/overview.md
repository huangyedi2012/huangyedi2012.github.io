---
sidebar_position: 1
title: 训练框架综述
description: 大模型训练框架的定位地图——并行引擎（Megatron-LM / DeepSpeed / FSDP）、全流程框架（ms-swift / LLaMA-Factory）、RL 框架（verl）与组件库（Transformers + PEFT + TRL）各管哪一层，以及怎么按需求选型
keywords: [训练框架, ms-swift, Megatron-LM, DeepSpeed, verl, OpenRLHF, LLaMA-Factory, TRL, PEFT, Unsloth, 框架选型]
---

# 训练框架综述：从原理到能跑

:::note[这组文章的位置]
[分布式训练专题](../distributed-training/overview.md)讲并行的**原理**（显存两笔账、通信、TP / PP），[微调与对齐专题](../fine-tuning/overview.md)讲后训练的**方法**（SFT / DPO / GRPO）。这一组讲**工具**：把这些原理和方法封装成"一条命令能跑起来"的框架——每个框架是谁、管哪一层、什么时候选它。
:::

## 一张分层地图

框架不是平行的竞争关系，大多分布在不同的层上，越往上越省事、越往下越自由：

| 层 | 回答的问题 | 代表 |
| --- | --- | --- |
| 并行引擎 | 显存装不下、通信怎么切、几千卡怎么排 | Megatron-LM、DeepSpeed、PyTorch FSDP |
| 全流程训练框架 | 数据 → 模板 → 训练 → 部署一条龙 | ms-swift、LLaMA-Factory |
| RL 训练框架 | 大规模 RLHF / RLVR 的训练与 rollout 分离 | verl、OpenRLHF |
| 组件库 | 自己拼训练循环的积木 | HF Transformers + PEFT + TRL |
| 加速库 | 单卡提速、省显存的算子优化 | Unsloth |

上层框架通常"站在"下层引擎肩上：ms-swift 通过 `--backend megatron`、`--deepspeed zero3` 调用 Megatron-LM 与 DeepSpeed；verl 内部也用 FSDP 或 Megatron 做训练、vLLM / SGLang 做采样。

## 站内文章

- **[ms-swift：把微调流水线装进一条命令](./ms-swift.md)**——魔搭官方一站式框架：一条数据流穿到底、五分钟 LoRA 上手、命令速查、v4 / v5 对照
- **Megatron-LM**（🚧 计划中）——NVIDIA 的 TP / PP / EP 并行引擎，[张量并行](../distributed-training/tensor-parallel.md)与[流水线并行](../distributed-training/pipeline-parallel.md)的工业实现（[GitHub](https://github.com/NVIDIA/Megatron-LM)）
- **DeepSpeed**（🚧 计划中）——ZeRO 显存优化与 offload，[数据并行与 ZeRO](../distributed-training/data-parallel.md)的参考实现（[GitHub](https://github.com/deepspeedai/DeepSpeed)）
- **verl**（🚧 计划中）——字节开源的大规模 RLHF / RLVR 框架，[GRPO](../fine-tuning/grpo.md)等算法的工业级 rollout（[GitHub](https://github.com/volcengine/verl)）

## 怎么选

- 要"一条命令从 SFT 到 GRPO 到部署"、微调国产系或多模态模型 → **ms-swift**；
- 百卡以上预训练、MoE 大规模训练 → **Megatron-LM**（或经 ms-swift 的 `--backend megatron` 间接用它）；
- 显存优先、想用 ZeRO-3 / offload 又不想手写配置 → **DeepSpeed**（ms-swift 的 `--deepspeed zero3` 内置了常用配置）；
- 大规模 RLHF / RLVR、复杂 rollout 拓扑 → **verl**；
- 研究新算法、完全自定义训练循环 → **Transformers + PEFT + TRL** 自己拼；
- 单卡想快 → **Unsloth**（ms-swift 5 可 `--backend unsloth` 直接调用）。

## 延伸阅读

- 站内：[混合并行与工程实践](../distributed-training/practice.md)——并行引擎选型的原理视角 · [ms-swift](./ms-swift.md)
