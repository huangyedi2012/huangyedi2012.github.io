---
slug: /open-source/glide
sidebar_position: 1
title: GLiDE：从推理教师蒸馏决策模型
description: Fastino Labs 的论文 GLiDE（arXiv 2611.26509）：混合骨干双向化 + 255 路读出头的完整架构与公式——输入编码、注意力掩码、目标分布构造、0.3×CE + 0.7×KL 损失、多教师池化与免参数循环深度
keywords: [GLiDE, 蒸馏, reasoning teacher, KL 散度, log-linear pooling, Gated DeltaNet, 双向注意力, 读出头, 循环深度, 决策模型]
---

# GLiDE：从推理教师蒸馏决策模型

> **开发方 · Fastino Labs**：加州 Palo Alto 的应用研究实验室（2024 年创立，CEO Ash Lewis、COO George Hurn-Maloney），以开源信息抽取模型家族 GLiNER 起家（下载量 30M+，NVIDIA、Meta、Airbnb 等在生产使用），累计融资约 2,500 万美元（Khosla Ventures、微软 M12、Insight Partners），主打"小而专"的任务模型与自动训练 agent Pioneer——GLiDE 是其决策模型产品线。

Fastino Labs 的论文（arXiv [2611.26509](https://arxiv.org/html/2611.26509v1)，2026-11-19，CC BY 4.0）：**GLiDE: A Fast, Calibrated Decision Model Distilled from Reasoning Teachers**。家族覆盖 0.4B–27B。它是所有公开方案里数学写得最全的一篇，本页把架构和公式整理出来。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.8-27B（hybrid：16 full-attention 层 + 48 Gated DeltaNet 层，共 64 层） |
| 方法 | 4 阶段渐进训练 + 多教师蒸馏 |
| 损失 | $0.3 \times$ gold CE $+\ 0.7 \times$ KL(teacher‖student) |
| 校准 | **不做事后温度拟合**——校准直接来自训练目标 |
| 结果 | DI 0.4.1 Full **73.37**；ECE **2.1%**；median 92.9 ms（27B V1.2 为 71.52 / ECE 2.0%） |
| 榜单 | Decision Index 0.4.1 **=2** · Full 73.37 / Public 72.49 |

## 任务形式化

一条请求包含共享上下文 $c$ 和 $M$ 个问题，每个问题 $j$ 有 $K_j$ 个候选答案：

$$
\mathcal{R}=\left(c,\{(q_{j},\mathcal{A}_{j})\}_{j=1}^{M}\right), \qquad \mathcal{A}_{j}=\{a_{j,1},\ldots,a_{j,K_{j}}\}
$$

模型对每个问题输出一个归一化分布 $p_{\theta}(\cdot \mid u_{j}) \in \Delta^{K_{j}-1}$；部署时的决策与置信度就是：

$$
\hat{k}_{j}=\arg\max_{k\in[K_{j}]}p_{\theta}(k\mid u_{j}), \qquad \hat{p}_{j}=p_{\theta}(\hat{k}_{j}\mid u_{j})
$$

**输入编码**：state、问题、每个候选前拼一个选项码 token $\gamma_k$，末尾接"答案起始" token $s_{\text{ans}}$（读出就发生在这里）：

$$
x_{j}=\operatorname{Tok}\Bigl(c\oplus q_{j}\oplus\bigoplus_{k=1}^{K_{j}}(\gamma_{k}\oplus a_{j,k})\oplus s_{\mathrm{ans}}\Bigr)
$$

## 模型架构

### 混合骨干：16 层双向 + 48 层因果

注意力带一个掩码矩阵 $\Omega$：

$$
\operatorname{Attn}(Q,K,V;\Omega)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_{k}}}+\Omega\right)V, \qquad \Omega_{ij}=\begin{cases}0, & j\le i\\ -\infty, & j\gt i\end{cases}
$$

GLiDE 只改一处：把 **16 个 full-attention 层的 $\Omega$ 直接置零**（$\Omega=0$，双向注意力），让 state、问题、候选之间自由交互；其余 **48 个 Gated DeltaNet 层保持因果**（线性注意力的递归形式天然因果，改不了也不必改）。整个模型只做一次 prefill——没有逐 token 解码。

### 255 路读出头

取答案起始 token 的最后层隐状态，过一个 $255 \times d$ 的线性层得到选项码 logits：

$$
H_{j}=F_{\theta}(x_{j}), \qquad h_{j}=H_{j}[L_{j}]\in\mathbb{R}^{d}, \qquad z_{j}=W h_{j},\quad W\in\mathbb{R}^{255\times d}
$$

每个问题只用得上 $K_j$ 个选项码——**未用码的 logits 直接丢弃**，对剩下的 $K_j$ 个做 softmax：

$$
p_{\theta}(k\mid u_{j})=\frac{\exp(z_{j,k})}{\sum_{\ell=1}^{K_{j}}\exp(z_{j,\ell})}
$$

**训练时随机打乱选项顺序**，同一 permutation 同步作用于目标分布——防位置偏置。

## 训练目标：从教师分布到损失

**目标分布的构造**：让教师模型对每题出两个分布——"思考后作答"的 $q_{\text{think}}$ 和"直接作答"的 $q_{\text{direct}}$。按教师直答的置信度 $\kappa(x)=\max_{k}q_{\mathrm{direct}}(k\mid x)$ 分流，阈值 $\eta=0.8$：

$$
q=\begin{cases}\tfrac{1}{2}\,(q_{\mathrm{think}}+q_{\mathrm{direct}}), & \kappa(x)\lt\eta\\[2pt] q_{\mathrm{direct}}, & \kappa(x)\ge\eta\end{cases}
$$

教师自信时学它的直答；不自信时把"思考的收益"按对半混进目标。

**损失**：gold 交叉熵保底 + 对目标分布的 KL 蒸馏，$\alpha=0.3$：

$$
\mathcal{L}(\theta)=-\alpha\log p_{\theta}(y\mid x)+(1-\alpha)\,D_{\mathrm{KL}}(q\,\|\,p_{\theta})
$$

**多教师池化**：不同任务用不同教师组合——按任务族 $f$ 做 log-linear pooling：

$$
q_{f}(k\mid x)=\frac{\exp(s_{f,k}(x))}{\sum_{\ell=1}^{K_{x}}\exp(s_{f,\ell}(x))}, \qquad s_{f,k}(x)=\sum_{t=1}^{T}\lambda_{f,t}\log p_{t}(k\mid x)
$$

权重 $\lambda_{f,t}\in[0,4]$ 在 5% held-out 切片上最小化 gold NLL、两折交叉拟合求得。**Gold anchoring**：池化后的目标要做 gold 一致性检查，教师共识与金标冲突时替换为 gold-anchored 目标，限制教师错误的传播。**弃权**：知识题把 "I don't know" 当普通选项，弃权目标来自起始学生自身的置信度——知识不够就学着说"不知道"。

## 四阶段渐进训练

1. **Stage 1 推理教师**：LoRA（rank 64）两步——先用约 6,400 条"推理后答对"的样本训练（next-token + answer CE）；再让模型对约 135K 问题思考，收集 post-thinking 概率分布，第二个 LoRA 轮直接预测分布；
2. **Stage 2 单次前向转换**：去 causal mask + 加 readout，多教师软目标蒸馏——"把推理的收益蒸馏进单次前向"就在这一步；
3. **Stage 3 五个短轮**：每轮与上一轮权重平均，防分布漂移：

$$
\theta_{3,r}=\tfrac{1}{2}\bigl(\theta_{3,r-1}+\tilde{\theta}_{3,r}\bigr)
$$

4. **Stage 4 最终 post-training**：重建混合数据，多教师路由软目标；发布模型 = **两个独立 seed 的权重平均**。

优化细节：最终阶段全参微调，AdamW，lr $10^{-6}$，batch 128，2,928 步（1 epoch）；每个 seed 约 6 小时 × 8 张 B200。**训练后不拟合温度**。

## 免参数的循环深度

榜单版 GLiDE（非 V1.2）还加了一招**参数无关的推理时扩容**：挑两个层块各跑两遍，用阻尼不动点迭代混合——

$$
x_{k+1}=x_{k}+\eta\,[F(x_{k})-x_{k}],\qquad k=0,1,\quad \eta=\tfrac{1}{2}
$$

$x_0$ 是块输入、$x_2$ 传给下一层。这等价于 weight-tied / recurrent-depth 网络（与 Universal Transformer、CoT 里的迭代思想同源）：**加了计算但不加任何可训练参数**。阻尼系数限制了对下游层的分布偏移——实验里不带阻尼（$\eta=1$）反而更差。held-out 上这一招值 **+0.86 分**。

## 训练数据

- 全流程 **>1.6M distinct questions、>500 task families、约 2.3B training tokens、267 screened domains**；
- 最终阶段 **374,720 条**（377,942 条去重后移除 3,222 条）；
- 小模型蒸馏用 3.4M questions 语料（标签生成 22 GPU 上 4.5 小时）。

## 结果

- 榜单口径（DI 0.4.1）：$\mathrm{Full}=0.6\,S+0.4\,O$（S=同技能私测、O=新领域私测）；GLiDE V1.2 **71.52**（225 模型时第 1），**GLiDE**（凸组合 + 循环深度）**73.37**，ECE 2.1%，latency 122 ms；
- 校准：mean confidence 82.6% vs accuracy 81.5%；conf≥0.9 保留 56.0% 答案、其中 97.4% 正确；**Brier 0.257**；
- 消融（125K 样本）：causal+gold 60.42 → 双向+gold 61.78 → 双向+软目标 62.59——**双向化和软目标蒸馏各有贡献**；
- 小模型蒸馏增益：0.8B +2.4 点、2B +1.1 点。

## 原文

- [GLiDE (arXiv 2611.26509)](https://arxiv.org/html/2611.26509v1)
