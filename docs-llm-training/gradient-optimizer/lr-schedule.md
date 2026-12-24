---
sidebar_position: 4
title: 学习率调度与 warmup
description: η 为什么不是常数——Adam 初期为什么需要 warmup、cosine/linear/inverse-sqrt/WSD 的形状与取舍、峰值学习率随模型与 batch 怎么调、调度器为什么必须按优化器步数走
keywords: [学习率调度, learning rate schedule, warmup, 预热, cosine, 余弦退火, 线性衰减, inverse sqrt, WSD, warmup-stable-decay, 峰值学习率, batch size, AdamW, 梯度累积]
---

# 学习率调度与 warmup：η 不是常数

:::note[位置]
前置：[优化器](./optimizers.md)——知道更新式 $\theta \leftarrow \theta - \eta(\cdots)$，以及 Adam 的 $\hat m/\sqrt{\hat v}$ 与偏差修正。本篇回答：**更新公式里的学习率 $\eta$ 为什么不能从头到尾用一个值**——开头怎么升温、中后段怎么降温、峰值取多少。预训练里这些参数的配方表见[预训练配方](../pretraining.md)，训练循环三步的全景见[综述](./overview.md)。
:::

更新公式里 $\eta$ 通常被当成常数，但实际训练里它是一条三段的曲线 $\eta(t)$：**开头几百~几千步从近 0 升到峰值（warmup）→ 中段维持或平滑变化（主体调度）→ 末尾降到峰值的约 10% 或近 0（decay / 退火）**。三段分别在对付不同的问题。

## 为什么不能一上来就用峰值：warmup

偏差修正已经把 Adam 的「$m$、$v$ 从 0 起步的系统性低估」补掉了，但**补不了方差**：训练最初几百步样本太少，$\hat m$、$\hat v$ 噪声大，梯度方向本身也不平稳（权重还在初始化附近）。如果这时直接用峰值 $\eta$，Adam 会按逐坐标归一后的幅度给出约 $\eta$ 的步长——**方向和尺度都不可靠时，大 $\eta$ 会把噪声当信号走**，典型表现是开头 loss spike，严重的直接发散。

**warmup** 就是在最前面加一个斜坡：$t \le T_w$ 时把 $\eta$ 从近 0 线性升到峰值 $\eta_{\max}$，

$$
\eta_t = \eta_{\max}\cdot\frac{t}{T_w}
$$

让动量先攒到稳定、权重离开初始化区域，再踩到峰值油门。LLM 的 warmup 通常取**几百 ~ 数千步**（或总步数的几个百分点）。

为什么 Adam 尤其需要这一步：它把每个坐标的更新归一化到约 $\eta$ 的量级，哪怕是初始化阶段噪声很大的小坐标，也会被放大成约 $\eta$ 的一步；方向不可信时，这个步长越大越危险。SGD 没有这层归一化，但 Transformer 的训练实践中同样普遍配 warmup。

## 峰值学习率取多少

$\eta_{\max}$ 没有万能公式，主要看四件事：

| 因素 | 变化 | 峰值 lr 的走向 |
| --- | --- | --- |
| 模型规模 | 8B → 70B | 越大越小：8B 量级约 3e-4，70B 量级约 1.5e-4；大模型对大步长更敏感 |
| global batch | batch 增大 | 梯度噪声变小，通常允许更大 lr；SGD 经验是线性缩放，Adam 系常用平方根缩放，但有上限，仍需小规模校准 |
| 优化器 | AdamW → Lion / Muon 等 | 更新规则不同，合适 lr 可能差一个量级，不能直接平移配置 |
| 数据 / 序列长度 | 任务、上下文变化 | 梯度噪声和曲率都变，需要重新探边界 |

注意 batch 变大不只影响 lr：固定总 token 数时优化器步数 $T$ 会变少，而 cosine 这类调度是按步数画的，**改 batch 要连总步数、warmup 和峰值一起重配**。经验上以「跑一小段不出现 loss spike、梯度范数稳定」作为可用的峰值起点，不要直接照抄别的模型。

## Warmup 之后：主体调度与退火

记 $t$ 为优化器步数、$T$ 为总步数、$T_w$ 为 warmup 步数、$\eta_{\min}$ 为末尾学习率（常取 $0.1\,\eta_{\max}$）。warmup 之后常见的选择：

| 调度 | 形状 | 特点 |
| --- | --- | --- |
| **constant** | warmup 后一直 $\eta_{\max}$ | 最简单；末期噪声不收敛，通常只作基线 |
| **cosine 衰减** | 平滑下降：开头慢、中段快、尾段慢，降到约 $\eta_{\min}$ | GPT / Llama 系标配；**必须先知道总步数 $T$** |
| **linear 衰减** | 从峰值线性降到 0 或 $\eta_{\min}$ | 简单直接，配方与消融里常见；同样依赖 $T$ |
| **inverse sqrt** | warmup 后 $\eta_t=\eta_{\max}\sqrt{T_w/t}$ | 原版 Transformer 用的形式；没有明确终点、尾部降得慢，现在 LLM 较少用作最终配方 |
| **WSD** | warmup → 长时间平台 $\eta_{\max}$ → 末端短退火 | 训练长度可以后期再定，退火段还能换高质量数据（MiniCPM 等） |

### cosine 的公式

$$
\eta_t =
\begin{cases}
\eta_{\max}\cdot\dfrac{t}{T_w}, & t \le T_w \\[6pt]
\eta_{\min} + \dfrac{\eta_{\max}-\eta_{\min}}{2}
\left(1+\cos\!\left(\pi\dfrac{t-T_w}{T-T_w}\right)\right), & T_w < t \le T
\end{cases}
$$

在 $t=T_w$ 时取到 $\eta_{\max}$，$t=T$ 时落到 $\eta_{\min}$。它把「前期敢走、后期细修」写进了一条连续曲线里，但代价是总步数 $T$ 要一开始就定下来——中途延长训练，得把后半段曲线重画。

### WSD 为什么流行

WSD（warmup–stable–decay）把「降下来」推迟到最后：中间长时间保持峰值，最后留一段（常见约总步数的 10%）做退火，linear 或 cosine 降到 $\eta_{\min}$。好处有两个：

- **训练长度可后期决定**：稳定段的任何 checkpoint 都还没退火但「能用」，想继续训就继续留在稳定段，想收尾就进入退火；
- **退火和高质量数据配合**：最后那段低 lr 正好用来吃整理好的高质量数据（见[预训练配方](../pretraining.md)的「退火阶段换入最高质量数据」）。

代价是：如果不留够退火预算、直接截断在稳定段，模型效果会明显差一截。

## 为什么后期一定要降

一句话：**学习率是梯度噪声的「温度」**。随机梯度更新在谷底附近的抖动幅度随 $\eta$ 正相关（步长越大，围绕极小值的噪声球越大）。前期用大 $\eta$ 快速下降、跨过糟糕的局部地形；到了后期，大 $\eta$ 会让损失在谷底来回晃、下不去，降低 $\eta$ 才能让它稳稳落进去。

常见做法是 cosine 降到峰值的约 10% 而不是 0（保留一点移动能力），或者 WSD 短退火降到接近 0；同时后期低 lr 段往往配上更好的数据，这部分收益常被称为「退火收益」。

## 工程上：调度器按什么步数走

调度是最容易写错一两行的地方，关键是分清 **micro-batch 步** 和 **优化器步**：

- **梯度累积时，`scheduler.step()` 必须跟 `optimizer.step()` 同一频率**，一轮累积 $k$ 个 micro-batch 才走一个优化器步。如果每个 micro-batch 都调一次调度器，warmup 和 decay 会快 $k$ 倍跑完（1000 步 warmup 实际只过了 100 个优化器步），曲线全歪；
- **总步数按优化器步算**：$T \approx \text{总 token 数} / \text{每优化器步 token 数}$，而每步 token 数 = micro-batch × 梯度累积 × 数据并行规模 × 序列长度；任何一项改了，都要回头检查 $T$ 和 lr；
- **续训要恢复调度器状态**：只存模型和优化器、不存 scheduler 的 `step`/`state_dict`，恢复后会从头再 warmup 或从曲线错误的位置开始 decay；
- **AdamW 的 weight decay 也乘 $\eta$**：解耦衰减项是 $\eta\lambda\theta$，所以 lr 退火后正则强度也会同步变弱，调 $\lambda$ 时要有这个预期。

## LLM 调度速查

| 项 | 常用做法 | 原因 |
| --- | --- | --- |
| warmup | 线性升到峰值，数百 ~ 数千步 | 躲开 Adam 初期的方差与方向不稳 |
| 峰值 lr | 8B 量级 ≈ 3e-4，70B 量级 ≈ 1.5e-4 | 模型越大越小，随 batch / 优化器重调 |
| 主体调度 | cosine 降到峰值 ~10%，或 WSD | cosine 定总步数；WSD 长度灵活 |
| 退火 | 末端约 10% 降 lr，换高质量数据 | 收敛 + 数据退火收益 |
| 调度步数 | 优化器 step，不是 micro-batch | 梯度累积不改变优化器步 |

## 常见坑

- **scheduler.step 按 micro-batch 走**：warmup/衰减快 $k$ 倍，训练提前「早衰」；
- **改了 global batch 不重配调度**：DP / PP / 梯度累积一动，每步 token 数和总步数都变，峰值、warmup、$T$ 得一起对齐；
- **cosine 中途想延长训练**：曲线按原 $T$ 已经画完，只能重画后半段；需要弹性长度就用 WSD；
- **续训忘了 scheduler 状态**：重新 warmup 或从错误步数开始 decay；
- **warmup 拍脑袋太短或太长**：太短开头 spike，太长白烧前期算力；看梯度范数与 loss 调。

## 延伸阅读

- SGDR: Stochastic Gradient Descent with Warm Restarts（Loshchilov & Hutter, 2017）——cosine 退火
- Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour（Goyal et al., 2017）——linear scaling 与 warmup
- Attention Is All You Need（Vaswani et al., 2017）——inverse sqrt + warmup 的原始写法
- MiniCPM（2024）——WSD 调度的实践
- 站内：[优化器](./optimizers.md) · [预训练配方](../pretraining.md) · [数据并行与 ZeRO/FSDP](../distributed-training/data-parallel.md)（global batch 与梯度累积） · [梯度与优化器综述](./overview.md)
