---
sidebar_position: 2
title: ms-swift：把微调流水线装进一条命令
description: 魔搭官方训练框架 ms-swift 入门——它解决什么问题、从数据到部署的一条数据流、五分钟 LoRA 微调上手、命令速查、数据集格式、v4 与 v5 的关系、与 TRL / LLaMA-Factory / verl 的选型
keywords: [ms-swift, SWIFT, ModelScope, 魔搭, 微调框架, 训练框架, LoRA, QLoRA, DPO, GRPO, Megatron, vLLM, Ray]
---

# ms-swift：把微调流水线装进一条命令

:::note[前置]
[SFT](../fine-tuning/sft.md)、[LoRA / QLoRA](../fine-tuning/peft.md)、[DPO](../fine-tuning/dpo.md)、[GRPO](../fine-tuning/grpo.md) 讲的都是**方法**，这一篇讲**工具**：怎么把这些方法真正跑起来。显存与并行的背景见[分布式训练综述](../distributed-training/overview.md)；底层引擎（Megatron / DeepSpeed / FSDP）各管什么见[混合并行与工程实践](../distributed-training/practice.md)。
:::

## 它是什么

**ms-swift**（Scalable lightWeight Infrastructure for Fine-Tuning）是阿里**魔搭社区（ModelScope）**官方开源的大模型与多模态模型训练框架。它不是一种新算法，而是把"加载模型 → 处理数据 → 训练 → 推理 → 量化 → 部署"整条链路打包成一套命令行和 Python API。论文发表于 AAAI 2025，Apache 2.0 许可。

截至 2026 年 12 月的能力一览：

| 维度 | 支持情况 |
| --- | --- |
| 模型 | 600+ 纯文本模型、400+ 多模态模型：Qwen3.5、Qwen3-VL、DeepSeek-V4、InternLM3、GLM4.5、Kimi-K3、Llama4 等 |
| 训练阶段 | 预训练 `swift pt`、监督微调 `swift sft`、偏好对齐与强化学习 `swift rl` |
| 微调方式 | 全参、LoRA、QLoRA（v4 另有 LISA、ReFT、LLaMA-Pro、LoRA-GA 等轻量 tuner） |
| 对齐 / RL 算法 | DPO / ORPO / SimPO / KTO / CPO / 奖励模型 / PPO / GRPO（含 DAPO、GSPO、CISPO、CHORD 等变体）/ RFT / GKD 蒸馏 |
| 任务类型 | 生成、序列分类、Embedding、Reranker、决策打分 |
| 训练后端 | transformers、Megatron（TP / PP / CP / EP 并行）、unsloth |
| 运行方式 | 本地 torchrun、Ray、远程（本机没有 GPU 也能训） |
| 推理 / 部署 | vLLM / SGLang / transformers 采样，OpenAI 兼容接口 |
| 量化导出 | GPTQ / AWQ / FP8 / BNB |
| 硬件 | NVIDIA / AMD GPU、昇腾 NPU、昆仑芯、沐曦、摩尔线程、Apple MPS、CPU |

## 为什么需要它

自己用 Transformers 从零搭一次微调，会撞上三堵墙：

1. **每个模型的"方言"不同**。chat template、特殊 token、思考块、工具调用格式、多模态预处理，换一个模型就要重写一遍。swift 用**模板（template）层**把这些收口：数据只写一份标准 `messages`，模板负责编码成 token 序列和 loss mask。
2. **显存与并行的配置繁琐**。DeepSpeed、FSDP、Megatron 各有一套配置文件。swift 用 `--backend` 选引擎、`--parallel_spec dp4tp2pp2` 一行描述并行布局，transformers 与 Megatron 后端共用同一套参数。
3. **RL 的基础设施最重**。GRPO 要同时跑训练器和 vLLM 采样器、同步权重、挂奖励函数，Agent 场景还要多轮工具调用和沙箱。`swift rl` 把这些打包：采样器独占 GPU 或与训练器共卡、异步采样、只传增量的权重同步、采样器按负载扩缩容。

另一个实际好处是**跟进快**：Qwen、DeepSeek、GLM 等新模型发布当天（Day-0）通常就能训。

## 架构：一条数据流穿到底

```text
数据（jsonl / ModelScope·HF 数据集）
  │  预处理器：sharegpt / alpaca / chosen-rejected 等格式 → 标准 messages
  ▼
模板编码：messages → input_ids + labels（loss mask）+ 多模态张量
  ▼
模型 + Tuner：基座权重 + lora / full / trainable_tokens
  ▼
训练器：SFT / DPO / GRPO …   ← 后端 transformers 或 Megatron；运行方式 local / Ray / remote
  ▼
checkpoint ──► swift merge ──► swift deploy / eval / export
```

把这一组文章里的概念对到 swift 上：

| 文章里的概念 | 在 ms-swift 里 |
| --- | --- |
| [chat template 与 loss mask](../fine-tuning/sft.md) | 模板层自动完成，默认只对 assistant 回复计损；在某条 assistant 消息上加 `"loss": false` 可逐轮关闭 |
| [LoRA / QLoRA](../fine-tuning/peft.md) | `--tuner lora`，`--lora_rank` / `--lora_alpha` / `--target_modules all-linear`；QLoRA 再加 `--quant_method bnb --quant_bits 4` |
| [DPO 及变体](../fine-tuning/dpo.md) | `swift rl --rl_type dpo`，ORPO / SimPO / KTO / CPO 换 `--rl_type` 即可 |
| [RLHF 与 PPO](../fine-tuning/rlhf.md) | 奖励模型 `--rl_type rm`，PPO `--rl_type ppo` |
| [GRPO 与可验证奖励](../fine-tuning/grpo.md) | `--rl_type grpo`：`--num_generations` 是组大小，`--beta` 是 KL 系数，`--orm` 挂奖励函数 |
| [分布式并行](../distributed-training/overview.md) | `--parallel_spec dp4tp2pp2` 描述布局，`--deepspeed zero3` 用内置 ZeRO 配置 |

## 五分钟上手

```shell
pip install 'ms-swift>5.0.0-dev'
```

装完有个坑要先知道：**`swift` 命令默认仍然运行 v4**，要加环境变量 `USE_SWIFT_V5=1` 才切到 v5——两套 CLI 共存在同一个包里（下文单独讲怎么选）。下面的命令都以 v5 为例。

```shell
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset 'swift/self-cognition#600' \
    --tuner lora \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --max_length 2048 \
    --output_dir output/sft
```

- `--dataset` 既可以是 Hub 上的数据集 id，也可以是本地 `jsonl` 路径；`#600` 表示采样 600 条。`swift/self-cognition` 是内置的"自我认知"数据集，教模型回答"你是谁、谁开发的你"。
- 模型和数据默认从 ModelScope 下载，想走 Hugging Face 加 `--use_hf true`。
- 4B 模型的 bf16 权重约 8 GB，LoRA 只训其中极小一部分，一张 16~24 GB 的消费级显卡就够。

训练完直接对话（`<run_name>` 换成日志里打印的实验名）：

```shell
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --adapters 'output/sft/<run_name>/checkpoint-final' \
    --eval_human true
```

合并 LoRA、起一个 OpenAI 兼容服务：

```shell
USE_SWIFT_V5=1 swift merge --adapters 'output/sft/<run_name>/checkpoint-final'
USE_SWIFT_V5=1 CUDA_VISIBLE_DEVICES=0 swift deploy --adapters 'output/sft/<run_name>/checkpoint-final' --sampler vllm
```

## 命令速查

| 命令 | 做什么 | v4 里的对应 |
| --- | --- | --- |
| `swift pt` | 预训练 / 继续预训练 | 同名 |
| `swift sft` | 监督微调（LoRA 或全参），也负责分类 / Embedding / Reranker 任务 | 同名 |
| `swift rl` | DPO / PPO / GRPO / GKD 等偏好与强化学习 | `swift rlhf`（仍是兼容别名） |
| `swift infer` | 交互或批量推理，也能生成候选数据 | 同名；v4 的 `swift sample` 并入 |
| `swift merge` | 把 LoRA 合并进基座 | `swift merge-lora` |
| `swift deploy` | 起 OpenAI 兼容接口（vLLM / SGLang） | 同名 |
| `swift eval` | 评测 | 同名 |
| `swift export` | 量化导出、推送到 ModelScope / HF | 同名 |

不写脚本的时候有 **TrainBench**（原 `swift webui`）：`npm install -g @modelscope/trainbench` 后运行 `trainbench`，可以看训练曲线、在画布上拖节点连工作流。训练日志用 `--report_to tensorboard / swanlab / wandb` 上报。

## 数据集：一份 messages 走天下

标准格式每行一条 `messages`，和 OpenAI 的对话结构一致：

```json
{"messages": [{"role": "system", "content": "你是一个有用的助手"}, {"role": "user", "content": "1+1 等于几"}, {"role": "assistant", "content": "等于 2"}]}
```

在此之上按任务加列：

| 任务 | 额外要求 |
| --- | --- |
| 预训练 | 只有一条 assistant 消息，整段文本都计损 |
| DPO / ORPO / SimPO 等偏好 | `messages` 为正例，`rejected_messages` 给负例对话；同一 prompt 下只写负例回复用 `rejected_response` |
| KTO | 加 `label`（true / false），不需要成对 |
| PPO / GRPO / GKD | `messages` 以 user 结尾、不带回答；额外列（如 `solution`）原样透传给奖励函数 |
| 序列分类 / 回归 | 加 `label` |
| 多模态 | `content` 从字符串换成 OpenAI 的 content parts（`image_url` / `video_url` / `audio_url`） |

例如 GRPO 用的数学题：

```json
{"messages": [{"role": "user", "content": "计算 1+1，把答案写在 \\boxed{} 中。"}], "solution": "2"}
```

手头的旧数据不用重写：sharegpt、alpaca、`chosen` / `rejected`、query-response 这些格式按**列名**自动转换，列名不规范的用 `--columns '{"question_text":"query","answer_text":"response"}'` 做个映射。

## 跑一个 GRPO

对照 [GRPO 与可验证奖励](../fine-tuning/grpo.md)，这张卡训练、那张卡采样：

```shell
# pip install vllm math-verify
USE_SWIFT_V5=1 \
CUDA_VISIBLE_DEVICES=0,1 \
swift rl \
    --rl_type grpo \
    --model Qwen/Qwen3.5-4B \
    --dataset 'AI-MO/NuminaMath-TIR#5000' \
    --parallel_spec dp1 \
    --sampler_parallel_spec dp1 \
    --vllm_gpu_memory_utilization 0.8 \
    --vllm_max_model_len 4096 \
    --generation_batch_size 8 \
    --num_generations 8 \
    --max_length 2048 \
    --temperature 1.0 \
    --orm accuracy \
    --beta 0.04 \
    --gradient_accumulation_steps 8 \
    --max_steps 100 \
    --logging_steps 1 \
    --save_steps 50 \
    --output_dir output/grpo
```

- GPU 0 跑训练器，GPU 1 跑 vLLM 采样器（`--sampler_mode colocate` 则两者共用 GPU、按阶段调度）；
- 每轮读 8 条 prompt，每条采 8 个回答，组内归一化得到 advantage——这就是 GRPO 里替掉价值模型的那一步；
- `--orm accuracy` 用答案匹配当奖励，`--beta 0.04` 是 KL 惩罚系数。

## v4 还是 v5

ms-swift 5.0 于 2026 年 12 月发布，官方的建议很直接：

| 你的情况 | 用哪套 | 怎么开 |
| --- | --- | --- |
| 已有能跑的 4.x 脚本 / CI；或依赖 `swift rollout`、v4 的 server 模式 RL、独立的 `swift megatron` 入口 | v4 | 默认，什么都不用做 |
| 新写脚本；需要 Agentic RL、`swift.dev`、TrainBench，或一套 CLI 同时覆盖 transformers / Megatron 与 local / Ray / remote | v5 | `USE_SWIFT_V5=1` |

常见的写法差异（v5 遇到旧参数会报错并提示新写法，不会静默忽略）：

| v4 | v5 |
| --- | --- |
| `swift rlhf --rlhf_type dpo` | `swift rl --rl_type dpo` |
| `--tuner_type lora`（3.x 时代叫 `--train_type`） | `--tuner lora` |
| `--use_vllm true` + `--vllm_mode colocate` | `--rollout_sampler vllm` + `--sampler_mode colocate` |
| `--reward_funcs` / `--prm_funcs` | `--orm` / `--prm` |
| `swift megatron sft` | `swift sft --backend megatron` |
| `--use_ray true` | `--mode ray`（v5 默认就是 Ray，`--mode local` 回到 torchrun） |
| Python：`swift.llm` 的 `SftArguments` / `sft_main` | `swift.dev` 的 `TrainConfig` / `run_sft` |

v5 还有两处收紧：`--tuner` 只保留 `lora`、`full`、`trainable_tokens`（QLoRA、DoRA、rsLoRA 变成 LoRA 的开关，LISA、ReFT、LLaMA-Pro 等已退役）；`swift.rl` 系列在线 RL 强制走 Ray（远程模式除外）。

## Python API

命令行够用的场景不必写 Python；要改训练循环时，v5 的 `swift.dev` 把配置拆成了一组 dataclass，`import swift.dev` 永远是 v5，不用设环境变量：

```python
from swift.dev.config import (
    CheckpointConfig, DatasetConfig, DistributedConfig,
    ModelConfig, TemplateConfig, TrainConfig, TunerConfig,
)
from swift.dev.recipe.sft import run_sft

run_sft(
    model_config=ModelConfig(model='Qwen/Qwen3.5-4B', torch_dtype='bfloat16'),
    template_config=TemplateConfig(max_length=2048),
    dataset_config=DatasetConfig(dataset=['swift/self-cognition#600'], split_dataset_ratio=0),
    train_config=TrainConfig(
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
    ),
    distributed_config=DistributedConfig(mode='ray', parallel_spec='dp1'),
    checkpoint_config=CheckpointConfig(output_dir='output/sft', save_steps=100, save_total_limit=2),
    tuner_config=TunerConfig(tuner='lora', lora_rank=8, lora_alpha=32, target_modules=['all-linear']),
)
```

再往下一层是一组 builder，可以自己组装模型、loss、reward 和采样器。自定义奖励函数、loss、对话模板则通过 `--external_plugins` 挂插件，不必改安装包。

## 和其他框架怎么选

| 框架 | 定位 | 与 ms-swift 的关系 |
| --- | --- | --- |
| **HF Transformers + PEFT + TRL** | 组件库，研究友好 | ms-swift 的 transformers 后端就建在 Transformers 与 PEFT 之上；直接用它们要自己拼模板、Trainer 和分布式，自由度最高 |
| **LLaMA-Factory** | 同类的一站式微调框架 | 定位相近（命令行 + WebUI + 多模型），按你要训的模型、算法和国产硬件支持来选 |
| **Unsloth** | 单卡训练提速、省显存 | ms-swift 5 可用 `--backend unsloth` 直接调用 |
| **verl / OpenRLHF** | 大规模 RL 框架 | 专注 RLHF / RLVR 的训练与 rollout 分离；ms-swift 覆盖面更广，从 SFT 一路到 RL 和部署 |
| **Megatron-LM / DeepSpeed** | 底层并行引擎 | 不在同一层：ms-swift 通过 `--backend megatron`、`--deepspeed zero3` 调用它们 |

几条选型经验：

- 微调 Qwen / DeepSeek / GLM / InternLM 等国产系或多模态模型，不想手写模板和预处理 → ms-swift 很合适；
- 要走完整的后训练链路（SFT → DPO → GRPO），训完直接 merge → deploy → eval → 量化 → 推 Hub → 一套命令搞定；
- 用昇腾等非 NVIDIA 硬件 → 支持列表里都有；
- 要魔改训练循环或研究新算法 → 先看 `swift.dev` 够不够用，不够就下沉到 Transformers / TRL 自己写；
- 已有 4.x 脚本 → 先留在 v4，对照[迁移指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/migration/)再切。

更完整的框架地图（Megatron-LM / DeepSpeed / verl / LLaMA-Factory / TRL 各管哪一层）见[训练框架综述](./overview.md)。

## 延伸阅读

- SWIFT: A Scalable lightWeight Infrastructure for Fine-Tuning（Zhao et al., 2024，AAAI 2025）——[arXiv 2408.05517](https://arxiv.org/abs/2408.05517)
- [ms-swift GitHub](https://github.com/modelscope/ms-swift)——README 里的新闻栏是看"最近支持了什么"的最快方式
- [Swift 5 文档](https://modelscope.github.io/ms-swift-space/zh/)：[命令行参数](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/cli/)、[自定义数据集](https://modelscope.github.io/ms-swift-space/zh/docs/latest/interfaces/custom-dataset/)、[v4 → v5 迁移指南](https://modelscope.github.io/ms-swift-space/zh/docs/latest/get-started/migration/)
- [Swift 4 文档](https://swift.readthedocs.io/zh-cn/latest/)——仍在用 4.x 时看这套
- 站内：[训练框架综述](./overview.md)（框架地图与选型速查）· [后训练综述](../fine-tuning/overview.md) · [参数高效微调](../fine-tuning/peft.md)（LoRA 公式与超参）· [GRPO 与可验证奖励](../fine-tuning/grpo.md) · [混合并行与工程实践](../distributed-training/practice.md)（Megatron / DeepSpeed / FSDP 选型）
