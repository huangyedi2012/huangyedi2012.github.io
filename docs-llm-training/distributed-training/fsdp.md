---
sidebar_position: 4
title: PyTorch FSDP 与 FSDP2
description: PyTorch 两代全分片数据并行的机制拆解——核心生命周期与参数/梯度/优化器三 shard 对齐不变量，FSDP1 的 FlatParameter / wrap 单元 / 混合精度 / 预取，FSDP2 的 fully_shard + DTensor 声明式分片，两代对照、HSDP 与迁移建议
keywords: [FSDP, FSDP2, fully_shard, DTensor, FlatParameter, HSDP, HYBRID_SHARD, 混合精度, torch.compile, torchtitan]
---

# PyTorch FSDP 与 FSDP2：原生的全分片数据并行

:::note[前置]
[数据并行与 ZeRO/FSDP](./data-parallel.md)——ZeRO 三阶段，以及 ReduceScatter / AllGather 各自在哪一步出现。
:::

上一篇把 FSDP 等价成了 ZeRO-3。这一篇拆 PyTorch 的**两代实现**：FSDP1（`FullyShardedDataParallel` 包装器，2.0 起稳定）和 FSDP2（`fully_shard` 组合式函数 + DTensor，2.5 引入 / 2.6+ 推荐）。机制同源，工程形态差异很大——这正是"选哪个、怎么迁移"的答案所在。

## 核心原理：一个单元的生命周期

FSDP 的一切机制都围绕一个不变量：**参数 shard、梯度 shard、优化器状态 shard 按卡一一对应**。rank i 只持有参数 shard i，那么它收到的梯度归约产物、它的 Adam 状态、它的 step 计算就都只关于 shard i——"参数只存 1/N"之所以不影响正确性，靠的就是这个对齐。按 **wrap 单元**（即一个分片域：FSDP1 里是 `auto_wrap_policy` 切出的子模块，FSDP2 里是调 `fully_shard` 的那个模块；大小记 $\Psi_u$）把一步走一遍：

1. **常驻态**：单元参数切成 N 份（FSDP1 拼成一维 `FlatParameter` 后均匀切，FSDP2 逐参数沿 dim-0 切），rank i 只留自己的 $2\Psi_u/N$；fp32 master 与 Adam 状态也只有对应的 $12\Psi_u/N$；
2. **前向算到这个单元**：N 张卡各交出自己的 shard，AllGather 拼出完整参数 $\Psi_u$（混合精度下顺带 cast 成 bf16）→ 前向计算 → **立刻丢掉非本地 shard**，显存回落到常驻态；
3. **反向算到这个单元**：参数已经丢了，再 AllGather 一次 → autograd 在完整参数上算出完整梯度 → **ReduceScatter 一步完成两件事**：跨卡平均（数据并行的要求）+ 按位置切分（ZeRO 的要求），rank i 只留下梯度 shard i；
4. **step**：优化器只在本地数据上工作——用梯度 shard i 更新参数 shard i——零通信。

![FSDP 执行时序与两代分片表示：左为一个 wrap 单元的生命周期——AllGather 参数、前向、释放非本地分片、反向（参数再次 AllGather）、ReduceScatter 梯度归约成本地 shard、优化器只更新本地 shard，下一单元的 AllGather 与当前反向重叠；右为分片表示对比——FSDP1 把单元参数拼平成 FlatParameter 并补零后均匀切成 4 份，FSDP2 逐参数 DTensor 沿 dim-0 均匀分片，无拼平无补零，过小参数自动按复制处理](/img/fsdp-flat-vs-dtensor.svg)

显存与通信的账与 ZeRO-3 完全一致：每卡常驻约 $16\Psi/N$，每步前向 AllGather + 反向 AllGather + 反向 ReduceScatter ≈ $3\Psi$；单元切得越多通信次数越多，但预取（prefetch）能让下一个单元的 AllGather 与当前单元的计算重叠。此外有一个旋钮——**前向用完丢不丢参数**：默认丢（FSDP1 的 `FULL_SHARD` / FSDP2 的 `reshard_after_forward=True`，即 ZeRO-3 语义）；设成不丢（FSDP1 的 `SHARD_GRAD_OP` / FSDP2 的 `reshard_after_forward=False`），参数常驻到反向结束，省掉反向那次 AllGather、通信降到 $2\Psi$，代价是峰值显存升回约 ZeRO-2 的水平。FSDP2 还能设小数做部分 reshard，在两端之间滑动。

## FSDP1：包装器 + FlatParameter

### 分片机制：wrap 单元

FSDP1 不直接对"每个参数"分片，而是先把模型切成一个个 **wrap 单元**（`auto_wrap_policy`，通常是每个 transformer block 一个单元），再对每个单元做三件事：

1. **拼平**：单元内所有参数展平拼接成一维 `FlatParameter`，补零（padding）到能被 world size 整除；
2. **均匀切 N 份**，每卡只留自己的 1/N；
3. 前向算到该单元时 **AllGather** 收齐完整参数 → 前向计算 → **立刻释放非本地分片**；反向算完该单元 → **ReduceScatter** 把梯度归约成本地 shard，优化器只更新本地 shard。

拼平的好处：一个单元只发一次大 AllGather（NCCL 对大消息效率高），而不是几十次小消息。

原理上多说一句：`FlatParameter` 不是给参数改名，而是一次真实的存储操作——PyTorch 不允许单个张量横跨多个 storage，所以 FSDP 为每个单元**新分配一整块 flat buffer**，把原参数搬进去，原参数变成指向它的视图；此后切分、AllGather、ReduceScatter 的对象都是这块 buffer，而不是几十个零散参数。补零（padding）是因为均匀切 N 份要求总大小能被 N 整除——每单元浪费不足 N 个元素，显存上可以忽略。

代价：参数的"身份"被抹掉了——名字、形状、逐参数的边界都淹没在一维 buffer 里，量化、卸载、差异化学习率、检查点都要绕开拼平层。这是后面所有麻烦的来源。

wrap 是硬要求：必须按层 wrap，让 AllGather 逐层触发；不 wrap（或把整个模型当成一个单元）意味着第一次前向就把整个模型 AllGather 到每张卡上——直接 OOM。

### 关键配置

| 配置 | 作用 | 常用值 |
| --- | --- | --- |
| `sharding_strategy` | 分片什么 | `FULL_SHARD`（= ZeRO-3）、`SHARD_GRAD_OP`（= ZeRO-2）、`NO_SHARD`（= DDP）、`HYBRID_SHARD`（节点内复制 + 节点间分片，即 HSDP） |
| `auto_wrap_policy` | 怎么切单元 | `transformer_auto_wrap_policy`（按层类切）或按参数量切 |
| `mixed_precision` | 精度 | `param_dtype=bf16`（计算）、`reduce_dtype=fp32`（梯度归约精度，防 FP16 跨卡求和溢出） |
| `backward_prefetch` | 通信重叠 | `BACKWARD_PRE`：反向时提前预取下一个单元的参数 |
| `limit_all_gathers` | 显存峰值 | True：别把 all-gather 结果提前囤起来 |
| `cpu_offload` | 卸载 | 参数 / 梯度放 CPU（ZeRO-Offload 思路） |
| `use_orig_params` | 参数视图 | 保留原始参数的名字与形状（新版默认 True） |

表中 `cpu_offload` 值得单独说：`CPUOffload(offload_params=True)` 把反向用完的参数、梯度卸到 CPU，优化器 step 在 CPU 上对本卡 shard 执行——思路与 ZeRO-Offload 相同，代价也相同：数据要过 PCIe、CPU 算 step 都慢，性能损失明显，且通常必须配激活重计算，属于"显存卡死才开"的开关。

初始化有两个坑：直接在每张卡上 `Model()` 会产生 N 份重复随机初始化，还吃 CPU 内存。正规做法是 **meta 设备建模型 + `to_empty` 物化 + 广播 rank 0 的参数**（`sync_module_states=True`），或建完直接加载 checkpoint。

### FSDP1 的痛点（FSDP2 的动机）

- **FlatParameter 抹掉参数身份**：按参数做量化、卸载、差异化学习率、检查点都要绕开拼平层，越做越 hack；
- **state dict 要专用 API**（`FULL_STATE_DICT` / `SHARDED_STATE_DICT` 两种模式），与生态 checkpoint 格式的兼容靠胶水；
- **wrap 边界决定一切**：切得太粗 → AllGather 峰值显存大；切得太细 → 通信碎片化；`auto_wrap_policy` 的层类写漏是常见的 OOM / 慢训原因；
- 与 `torch.compile` 等组合式特性的配合需要额外适配。

## FSDP2：fully_shard + DTensor

### DTensor 原理：声明式分片

FSDP1 用钩子把生命周期硬编码在包装器里（到点 AllGather、用完释放、算完 ReduceScatter），FSDP2 换成**声明式**：`fully_shard(module)` 是一个函数（不是包装器），它把模块的每个参数变成 `DTensor`——（本地 shard，`DeviceMesh`，placement）三元组。placement 声明这个逻辑张量在 N 张卡上怎么摆：`Shard(0)` 沿 dim-0 均匀切、`Replicate()` 每卡全量。参数的名字、形状、身份原样保留——"完整逻辑张量"始终存在，物理上每卡只有一份 shard。

算子作用在 DTensor 上时，框架按 placement 规则推导输出、需要跨卡数据时自动插入通信。FSDP2 在这个抽象上做数据并行：每个参数声明为 `Shard(0)`，单元边界上 AllGather 出全量参数做本地计算、ReduceScatter 把梯度切回 shard，预取按模块的执行顺序自动进行——"分什么、何时通信"从钩子里的固定流程，变成了布局声明的推论。没有 flat buffer、没有 padding，每个参数独立切（配图右下：$W_q$、$W_k$、$W_{\text{ffn1}}$、$W_{\text{ffn2}}$ 各占一行，切完后每一列就是一张卡拿到的各参数分片）；一维参数（norm、bias，dim-0 小于卡数）没法均匀切，自动按 `Replicate()` 处理。

这个抽象换来四样东西：

- **per-parameter 逻辑**：量化、卸载、差异化学习率都能直接按参数操作；
- **组合性**：与 `torch.compile`、activation checkpointing、量化训练、MoE 路由等特性直接组合——torchtitan（PyTorch 官方 LLM 训练参考实现）的默认路线；
- **HSDP 一行实现**：传一个 2D `DeviceMesh`（节点内复制、节点间分片），等价 FSDP1 的 `HYBRID_SHARD`；
- **checkpoint 原生化**：state dict 就是 DTensor，直接配 `torch.distributed.checkpoint` 做 sharded 保存与恢复。

分片旋钮 `reshard_after_forward`：`True`（默认，前向用完丢参数，ZeRO-3 语义）/ `False`（参数留到反向结束，省反向 AllGather，ZeRO-2 语义）/ 小数（部分 reshard，在两端之间滑动），见「核心原理」的旋钮段。

### 最小用法对比

FSDP1：

```python
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy, MixedPrecision, BackwardPrefetch,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from functools import partial

mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
wrap = partial(transformer_auto_wrap_policy,
               transformer_layer_cls={TransformerBlock})
model = FSDP(
    model,
    auto_wrap_policy=wrap,
    sharding_strategy=ShardingStrategy.FULL_SHARD,   # = ZeRO-3
    mixed_precision=mp,
    backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
    limit_all_gathers=True,
    use_orig_params=True,
)
```

FSDP2：

```python
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for block in model.layers:
    fully_shard(block, mixed_precision=mp)   # 每层一个分片单元
fully_shard(model, mixed_precision=mp)       # 根模块兜底（embedding / LM head 等）
```

两段代码的通信语义完全一致（Full shard：AllGather 参数、ReduceScatter 梯度），差别全在**参数的表示方式与组合方式**上。

## 两代对照

| | FSDP1 | FSDP2 |
| --- | --- | --- |
| API 形态 | 包装器类 | 组合式函数 |
| 参数表示 | 拼平 FlatParameter + padding | 逐参数 DTensor（dim-0 分片） |
| 分片均匀性 | 依赖 wrap 边界，有 padding 余量 | 每参数均匀切；过小参数复制 |
| state dict | 专用 API（FULL / SHARDED） | DTensor + `torch.distributed.checkpoint` |
| torch.compile | 需要适配 | 支持 |
| per-parameter 逻辑 | 难 | 直接可做 |
| HSDP | `HYBRID_SHARD` 策略 | 2D `DeviceMesh` |
| 版本 | 2.0+ 稳定 | 2.5 引入 / 2.6+ 推荐 |
| 官方态度 | 维护模式，不再加新特性 | 新特性落地处（torchtitan 默认） |

## 选型与迁移

- **新项目、torch ≥ 2.6**：直接 FSDP2，参考 torchtitan 的配方（FSDP2 + torch.compile + 选择性激活重计算）；
- **已有 FSDP1 且能跑**：不必急着迁。迁移 = `auto_wrap_policy` 换成对每层调 `fully_shard` + 初始化改成 meta + `to_empty`——通信语义不变，显存更均衡；
- **分片粒度（两代通用）**：粒度细 → 通信碎片化但峰值显存低；粒度粗 → 通信次数少但 AllGather 峰值高。默认"每个 transformer 层一个单元 + 根模块兜底"，再按显存余量调；
- **定位**：FSDP / FSDP2 是 **DP 维度**的原生实现；TP / PP / EP 的组合组装仍见[混合并行与工程实践](./practice.md)。

## 延伸阅读

- PyTorch FSDP 论文：Scaling PyTorch models with a fully sharded data parallel strategy（Zhao et al., 2023, arXiv:2304.11277）
- PyTorch 官方文档：`torch.distributed.fsdp`（FSDP1 与 FSDP2 两套 API）与 FSDP2 RFC
- torchtitan：PyTorch 官方 LLM 训练参考实现（FSDP2 默认）
- 站内：[数据并行与 ZeRO/FSDP](./data-parallel.md) · [混合并行与工程实践](./practice.md)
