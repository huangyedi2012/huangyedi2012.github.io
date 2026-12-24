---
sidebar_position: 1
title: 交叉熵与 KL 散度
description: 从 softmax、one-hot 与最大似然讲清交叉熵，理解软目标、KL 散度、温度与概率校准的关系
keywords: [交叉熵, KL 散度, 软目标, softmax, 温度缩放, 概率校准]
---

# 交叉熵与 KL 散度：分类损失的地基

后面几篇介绍的标签平滑、Brier 分数、Focal Loss、Ranked Probability Score 和 KL 辅助损失，都是围绕交叉熵做加减法。先把交叉熵、softmax 和 KL 散度之间的关系理清，后面的公式会好懂得多。

## 从 logits 到概率

模型对一个有 $K$ 个选项的问题，最后输出 $K$ 个实数分数，叫做 **logits**：

$$
z = (z_1, z_2, \dots, z_K)
$$

logits 本身没有约束，可正可负。通过 **softmax** 把它们变成和为 1 的概率分布：

$$
p_k = \operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad k = 1,\dots,K
$$

softmax 只关心 logits 之间的**相对差距**：给所有 logits 同时加一个常数，概率不变。两个选项的 logit 差 2，意味着概率比是 $e^2 \approx 7.4$ 倍。

## 交叉熵：只看正确选项

设正确答案的类别下标是 $y$。**交叉熵损失**（cross-entropy）是：

$$
\mathcal{L}_{\text{CE}} = -\log p_y
$$

也就是「模型给正确选项分配的概率越高，损失越小」。如果模型给正确选项 90% 的概率，损失约为 0.105；给 10% 的概率，损失约为 2.303；概率越接近 0，损失会迅速趋向无穷大。

写成对所有选项求和的形式，就需要用到 **one-hot 目标** $o_k$：只有正确选项 $k=y$ 时为 1，其余为 0。

$$
o_k =
\begin{cases}
1, & k = y \\
0, & k \ne y
\end{cases}
\qquad
\mathcal{L}_{\text{CE}} = -\sum_{k=1}^{K} o_k \log p_k = -\log p_y
$$

这两种写法完全等价；求和形式的好处是能自然推广到**软目标**：目标不一定只压在正确选项上。

### 为什么交叉熵就是最大似然

把模型输出的概率分布看成对正确答案的预测。数据集里每条样本的真实标签固定，模型想让这些标签出现的**似然**最大，等价于对每条样本的负对数概率求和最小：

$$
\max_\theta \prod_i p_\theta(y_i)
\quad\Longleftrightarrow\quad
\min_\theta -\sum_i \log p_\theta(y_i)
$$

所以用交叉熵训练分类模型，本质上就是在做最大似然估计。这也解释了为什么它和「给正确选项更高概率」的目标是一致的。

### 一个有用的性质：梯度就是「预测减目标」

对 logits 求梯度，softmax 加交叉熵的组合会得到一个非常干净的结果：

$$
\frac{\partial \mathcal{L}_{\text{CE}}}{\partial z_k} = p_k - o_k
$$

当模型预测 $p$ 和 one-hot 目标 $o$ 不一致时，梯度就按差值把 logits 往目标方向推。预测越自信地犯错，比如正确选项概率只有 0.01，梯度越大，损失也越大。这也意味着：交叉熵对「很自信但答错」的惩罚没有上限。（这个梯度是怎么算出来的、之后怎么被用来更新参数，见[反向传播](../gradient-optimizer/backpropagation.md)与[优化器](../gradient-optimizer/optimizers.md)。）

## 软目标：目标不一定非黑即白

有些任务里，真实答案本来就带有不确定性，或者教师模型能提供比单个标签更丰富的信息。这时可以把 one-hot 目标换成任意概率分布 $t = (t_1,\dots,t_K)$，用**软目标交叉熵**：

$$
\mathcal{L}_{\text{soft}} = -\sum_{k=1}^{K} t_k \log p_k
$$

比如一个「不可知」样本，没有任何证据能区分选项，合理的目标可以是均匀分布 $t_k = 1/K$；教师蒸馏时，$t$ 是教师模型的完整输出分布，保留了「正确选项之外，次优选项有多接近」的信息。

注意：one-hot 只是软目标的一个特例。软目标的取值范围在 0 到 1 之间、和为 1，不要求是 0/1。

## KL 散度：和交叉熵只差一个常数

**KL 散度**衡量两个概率分布 $t$ 和 $p$ 的差异：

$$
D_{\mathrm{KL}}(t \,\|\, p) = \sum_{k=1}^{K} t_k \log \frac{t_k}{p_k}
$$

把 log 拆开：

$$
D_{\mathrm{KL}}(t \,\|\, p)
= \sum_k t_k \log t_k - \sum_k t_k \log p_k
= -H(t) + \mathcal{L}_{\text{soft}}(t, p)
$$

其中 $H(t) = -\sum_k t_k \log t_k$ 是目标分布 $t$ 的熵，跟模型参数无关。

因此，**当目标 $t$ 固定时，最小化软目标交叉熵和最小化 KL 散度是同一件事**，两者的梯度也完全一样。区别只在于数值：KL 散度最小为 0（两个分布完全一致），交叉熵最小为 $H(t)$。

KL 散度有两个值得记住的特点：

- **非负**：$D_{\mathrm{KL}}(t \,\|\, p) \ge 0$，当且仅当 $t = p$ 时取 0。
- **不对称**：$D_{\mathrm{KL}}(t \,\|\, p)$ 和 $D_{\mathrm{KL}}(p \,\|\, t)$ 一般不同。前者常被叫作 forward KL 或 mass-covering，会重罚「教师给了概率、学生却给了接近 0」的情况；后者是 reverse KL 或 mode-seeking，会重罚「学生把概率放在教师认为不可能的地方」。蒸馏和锚定损失里选择哪个方向，会直接影响学生学到的分布形态。

## 温度：让分布变软或变硬

在 softmax 里加入一个正数温度 $T$：

$$
p_k(T) = \frac{e^{z_k / T}}{\sum_{j=1}^{K} e^{z_j / T}}
$$

- $T = 1$：普通的 softmax；
- $T > 1$：logits 差距被缩小，分布变得更平、更「谦虚」；
- $T < 1$：logits 差距被放大，分布变得更尖锐、更「自信」。

只要 $T > 0$，除以 $T$ 不改变 logits 的大小顺序，所以 **argmax 不变**，预测的类别不变，变的只是概率数值。训练时通常把 $T$ 固定为 1；模型训练完如果普遍过度自信，可以在校准集上拟合一个 $T$ 做后处理，见[温度缩放与 ECE](./calibration.md)。

## 准确率不等于校准

训练和评测时经常要区分两个问题：

- **判别力**：概率最大的那个选项对不对？用准确率衡量。
- **校准**：模型说「我有 80% 把握」时，它是不是真的在约 80% 的情况下答对？用 log loss、Brier 分数、ECE 等衡量。

一个模型可以准确率很高但很自信过头（说 99% 把握，实际只有 85% 正确），也可以准确率一般但概率很诚实。交叉熵同时受两者影响，但在模型容量足够大时，它并不保证输出概率恰好校准。

## 接下来

- [标签平滑](./label-smoothing.md)：把 one-hot 目标往均匀分布拉一点，抑制过度自信；
- [Brier 分数](./brier-score.md)：直接对概率的平方误差建模，作为交叉熵的校准型辅助项；
- [Focal Loss](./focal-loss.md)：按样本难度给交叉熵加权；
- [Ranked Probability Score](./ranked-probability-score.md)：给有序类别设计的 CDF 平方误差；
- [KL 辅助损失](./auxiliary-kl.md)：用 KL 把模型锚在基座分布上、或约束选项顺序一致性；
- [温度缩放与 ECE](./calibration.md)：训练完之后怎么衡量和修正概率校准。
