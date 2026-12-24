---
sidebar_position: 2
title: 反向传播与梯度
description: 梯度从哪来——计算图与链式法则的数字示例、为什么一次反向拿到所有梯度、反向为什么比前向贵（6ND 里的 4ND）、梯度消失/爆炸与残差和归一化、梯度累积/裁剪/重计算的计算图解读
keywords: [反向传播, backpropagation, 计算图, 链式法则, 梯度, 梯度消失, 梯度爆炸, 自动微分, 梯度累积, 梯度裁剪, 激活重计算]
---

# 反向传播与梯度

:::note[位置]
前置（可选）：[交叉熵](../loss-functions/cross-entropy.md)——只需知道「损失衡量预测差多少」就够了；没读过也不影响本篇，推导中只把它当作损失函数 $\mathcal{L}$。本篇回答：**损失对几十亿个参数的梯度，是怎么一次反向扫描全部算出来的**。拿到梯度之后怎么更新参数，见[优化器](./optimizers.md)；梯度在多张卡之间怎么同步，见[数据并行](../distributed-training/data-parallel.md)。
:::

## 问题：一次前向，怎么顺手拿到所有梯度？

训练循环的中间一步：给定损失 $\mathcal{L}$，求它对每个参数的梯度 $\partial\mathcal{L}/\partial\theta_i$。7B 模型有 70 亿个参数，难道要求 70 亿次导数？

朴素方案都撑不住：

- **数值微分**（$\frac{\mathcal{L}(\theta+\epsilon)-\mathcal{L}(\theta-\epsilon)}{2\epsilon}$）：每动一个参数就要做 2 次完整前向，7B 参数等于 140 亿次前向。只能用来 debug 梯度算得对不对；
- **前向模式自动微分**：一次扫描只得到「一个输入方向」的导数，对参数要逐个来——同样是几十亿次前向。

关键观察是形状：损失只有**一个输出**，却有几十亿个**输入**（参数）。**反向模式自动微分**（reverse-mode AD）正是为这种形状设计的——一次反向扫描拿到全部梯度，总成本约等于两次前向。**反向传播**（backpropagation）就是反向模式 AD 在神经网络上的实现。

## 计算图：链式法则的流水线

建图后，神经网络就是一张**计算图**：每个节点是一次基本运算（矩阵乘、加、ReLU……），每条边是数据流。链式法则说，复合函数的导数沿这条链一路乘下去：

$$
\frac{\partial\mathcal{L}}{\partial w} = \frac{\partial\mathcal{L}}{\partial\hat y}\cdot\frac{\partial\hat y}{\partial a}\cdot\frac{\partial a}{\partial z}\cdot\frac{\partial z}{\partial w}
$$

用最小网络把它走一遍（数字是真实算的，可以逐个验算）：

![反向传播数字示例的计算图：一个样本两个参数的最小网络，z = w·x，a = ReLU(z)，ŷ = v·a，L = ½(ŷ−y)²。前向（蓝实线）从 x=2、w=0.5 算出 z=1.0、a=1.0，乘参数 v=3 得 ŷ=3.0，对目标 y=1 算出 L=2.0，沿途存下中间量；反向（绿虚线）从 L 往回传梯度：dŷ=ŷ−y=2，乘本地导数依次得 da=2×v=6、dz=6×1=6、dw=6×x=12、dx=6×w=3、dv=2×a=2。每个节点只做「上游梯度 × 本地导数」，一次反向拿到所有参数的梯度](/img/backprop-computational-graph.svg)

### 前向：从左到右，顺手存下中间量

前向除了算出损失，还把沿途中间量（$z$、$a$、$\hat y$）留在显存里。这些「草稿」反向时全要用——**这就是激活显存的去向，也是激活重计算（不存、反向时局部重跑前向）能省显存的原因**（见[工程实践](../distributed-training/practice.md)）。

### 反向：从右到左，每个节点只做乘法

反向从 $\mathcal{L}$ 出发往回走。每个节点收到「上游梯度」（损失对它输出的导数），只需乘上自己的**本地导数**，就把梯度传给了自己的输入：

| 节点 | 本地导数 | 上游梯度 × 本地导数 |
| --- | --- | --- |
| $\hat y = v\cdot a$ | $\partial\hat y/\partial v = a = 1$；$\partial\hat y/\partial a = v = 3$ | $\mathrm{d}v = 2\times 1 = 2$；$\mathrm{d}a = 2\times 3 = 6$ |
| $a = \mathrm{ReLU}(z)$ | $z>0$ 时为 1，$z\le 0$ 时为 0 | $\mathrm{d}z = 6\times 1 = 6$ |
| $z = w\cdot x$ | $\partial z/\partial w = x = 2$；$\partial z/\partial x = w = 0.5$ | $\mathrm{d}w = 6\times 2 = 12$；$\mathrm{d}x = 6\times 0.5 = 3$ |

两条性质值得停在心上：

1. **每个节点只看本地信息**——收上游梯度、乘本地导数、传下游，不需要知道整个网络长什么样。亿级参数的网络因此能拆成流水线，分布式训练里「反向逐层产出梯度」才成为可能（这正是 DDP 梯度分桶 AllReduce 的前提，见[集合通信](../distributed-training/collectives.md)）；
2. **一次反向拿到所有梯度**——$\mathrm{d}w$、$\mathrm{d}x$、$\mathrm{d}v$ 全在这一次扫描里产出。参数再多，成本也只随网络深度线性涨。

## 反向为什么比前向贵：6ND 里的 4ND

[综述的算力账](../distributed-training/overview.md)里每个 token、每参数约 6 FLOPs：前向 2、反向 4。一句话版本：**前向每个权重只乘 1 次，反向每个权重要用到 2 次同样规模的矩阵乘**——一次把梯度传回上一层，一次产出自己的梯度。下面把这笔账拆开算。

### 把一层矩阵乘的账算清

设一层是 $Y = XW$：$X$ 是 $T$ 个 token 的输入（$T\times d_{in}$），$W$ 是权重（$d_{in}\times d_{out}$，参数量 $N = d_{in}d_{out}$），$Y$ 是输出（$T\times d_{out}$）。按「1 次乘加 = 2 FLOPs」：

| 阶段 | 算什么 | 矩阵乘规模 | 整批 FLOPs | 每 token、每参数 |
| --- | --- | --- | --- | --- |
| 前向 | $Y = XW$ | $(T\times d_{in})(d_{in}\times d_{out})$ | $2TN$ | 2 |
| 反向 | $\mathrm{d}X = \mathrm{d}Y\,W^\top$ | $(T\times d_{out})(d_{out}\times d_{in})$ | $2TN$ | 2 |
| 反向 | $\mathrm{d}W = X^\top \mathrm{d}Y$ | $(d_{in}\times T)(T\times d_{out})$ | $2TN$ | 2 |

反向拿到上游梯度 $\mathrm{d}Y$（形状同 $Y$）后，链式法则要求两样东西，各对应一次矩阵乘：

- $\mathrm{d}X = \mathrm{d}Y\,W^\top$——继续传给更早的层，让前面的层拿到梯度；
- $\mathrm{d}W = X^\top \mathrm{d}Y$——本层权重的梯度，交给优化器更新参数。

两次矩阵乘都和前向的 $XW$ 一样大，所以反向是 $2\times$ 前向：前向 $2ND$、反向 $4ND$，合计 $6ND$。

### 两个容易卡住的点

**$\mathrm{d}W$ 好像只要 $N$ 个数字，为什么也这么贵？** 它的定义是

$$
\mathrm{d}W_{ij} = \sum_{t=1}^{T} X_{ti}\,\mathrm{d}Y_{tj}
$$

要对全部 $T$ 个 token 做外积累加。**结果虽然只有 $N$ 个数，但算出它们需要 $T\times N$ 次乘加**，摊到每个 token 上就恰好等于一次前向矩阵乘。$\mathrm{d}W$ 可以省（推理时就不算），但省了就不是训练。

**为什么是 2 倍而不是「多一点点」？** 站到权重的视角最清楚：一个权重在前向里被用到 1 次（乘一次输入，贡献给输出）；反向里被用到 2 次——作为 $W^\top$ 的乘数把梯度传回输入，又作为被求导对象乘上输入和上游梯度存进 $\mathrm{d}W$。使用次数从 1 变 2，FLOPs 就必然是 2 倍。这是链式法则的固有结构，不是实现慢。

### 一个能验算的小例子

取 $d_{in}=2$、$d_{out}=3$，则 $N=6$，一个 token（$T=1$）：

- 前向：$XW$ 共 6 次乘加 = 12 FLOPs；
- 反向：$\mathrm{d}X$ 6 次 + $\mathrm{d}W$ 6 次 = 12 次乘加 = 24 FLOPs；
- 合计 36 FLOPs，正好等于 $6ND = 6\times 6\times 1$。

### 6ND 是近似，墙钟时间还要更贵

- **只算矩阵乘**：softmax、LayerNorm、激活、残差加法这些逐元素操作是 $O(\text{激活元素数})$，比矩阵乘低一个量级，通常忽略；embedding 查表与反向 scatter-add 也不是矩阵乘，若 $N$ 包含 embedding 参数，6ND 会略微高估；
- **注意力**：$QK^\top$、$AV$ 也是矩阵乘，但开销按 $O(T^2d)$ 而不是 $O(Td^2)$ 增长。上下文短时占比小，长上下文时实际 FLOPs 会超出 $6ND$；
- **实测比 2 倍更贵**：反向要读回前向存下的激活、写大量梯度，访存模式更差、串行依赖更多。FLOPs 账上是 2 倍，墙钟时间反向常到前向的 2–3 倍；
- **重计算**：反向时局部重跑前向，再补一个 $2ND$，变成 $8ND$（+33%，见[工程实践](../distributed-training/practice.md)）；
- 作为对照，推理只要前向 $2ND$/token，训练 $6ND$/token——贵 3 倍，多出来的 2 倍全在反向。

## 梯度指路：从斜率到最速下降

一维时导数是斜率：导数 $>0$ 说明参数调大损失也变大，该调小。多维时，梯度 $\nabla\mathcal{L}$ 把每一维的斜率拼成一个向量，指向**损失上升最快的方向**——所以更新永远走负方向：$\theta \leftarrow \theta - \eta\,\nabla\mathcal{L}$（步子多大 = 学习率 $\eta$，它的机制见[优化器](./optimizers.md)）。梯度大小的含义：**梯度大 = 这片参数很关键，动一点损失变很多；梯度 ≈ 0 = 已在平坦谷底，或卡在平台/饱和区**。

梯度是整条链的乘积，这也埋下了训练不稳定性的种子：

- **梯度消失**：链上连乘许多 $<1$ 的因子。sigmoid 导数最大只有 0.25，连乘 10 层就缩到 $4^{-10}\approx 10^{-6}$——深层几乎收不到信号，是早期深层网络训不动的元凶；
- **梯度爆炸**：连乘 $>1$ 的因子同样指数放大，一步更新直接把权重推出正常范围。

Transformer 的两大标配正是对着这两条去的：**残差连接**给梯度一条直通加法通路（加法节点把上游梯度**原样**分给两条输入支路，不经缩放），**归一化层**把每层的尺度拉回同一量级。

## 反向之后：工程里的高频操作

梯度张量与参数张量一一对应、形状相同（`w.grad` 对应 `w`）。几个高频操作，现在都能从计算图视角看懂：

| 操作 | 在计算图上发生了什么 |
| --- | --- |
| `loss.backward()` | 一次反向扫描，把梯度写进每个参数的 `.grad` |
| **梯度累积** | 不清空 `.grad` 连跑 k 个 micro-batch——「和的导数 = 导数的和」，等价于大 batch（配合 `no_sync()` 省通信，见[数据并行](../distributed-training/data-parallel.md)） |
| **梯度裁剪**（clip = 1.0） | 全局梯度范数超阈值就整体等比缩放：只改长度不改方向，专治梯度爆炸（[预训练配方](../pretraining.md)的默认项） |
| **激活重计算** | 前向中间量是反向的输入；不存就在反向时局部重跑前向，用算力换显存 |
| `no_grad()` / `.detach()` | 不建图：这段计算不需要梯度（推理、评估、冻结基座） |

训练循环的全部骨架就四行：

```python
optimizer.zero_grad()          # 清空上一批的 .grad（不清会累加）
loss = criterion(model(x), y)  # 前向：建图 + 存中间量
loss.backward()                # 反向：一次扫描填满所有 .grad
optimizer.step()               # 用梯度更新参数（机制见优化器篇）
```

## 常见坑

- **忘记 `zero_grad()`**：`.grad` 是累加语义，不清空就把所有历史 batch 的梯度混在一起，损失曲线诡异且不可复现；
- **先 detach 再参与损失**：中间量被 `.detach()`（或裹进 `no_grad()`）后就断了图，这条支路永远没有梯度——冻结基座时是故意的，别处就是事故（排查：`param.grad is None`）；
- **损失平均 vs 求和搞混**：梯度差一个 batch 大小因子。跨卡同步、梯度累积时归一化写错（该按 token 加权却简单除以步数），等效学习率就悄悄变了；
- **把「梯度小」当成「学完了」**：也可能在饱和区或梯度消失，要看损失曲线和权重实际更新幅度，别只盯梯度范数。

## 延伸阅读

- Deep Learning, Ch. 6.5（Goodfellow et al., 2016）——反向传播的经典讲解
- CS231n Notes: Backpropagation——链式法则与计算图的最佳入门材料
- 站内：[优化器](./optimizers.md) · [交叉熵的梯度：预测减目标](../loss-functions/cross-entropy.md) · [DDP 的梯度同步与分桶 AllReduce](../distributed-training/data-parallel.md)
