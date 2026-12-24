---
sidebar_position: 2
title: LLaMA 系列：现代默认配方（2023–2024）
description: LLaMA/Llama 2/Llama 3 三代技术报告拆解——RMSNorm、SwiGLU、RoPE、无 bias 四件套的出处与消融验证，GQA 的 KV cache 账，"数据重于架构"的 15T tokens 数据工程，RLHF→DPO 的对齐换挡，以及"默认底座"如何长出整个开源生态
keywords: [LLaMA, Llama 2, Llama 3, Llama 3.1, Herd of Models, RMSNorm, SwiGLU, RoPE, GQA, 默认架构, 开源模型, RLHF, DPO, 数据工程, 技术报告]
---

# LLaMA 系列：现代默认配方（2023–2024）

:::note[为什么必读]
2026 年开源生态里被微调最多的两个底座——[Gemma](/models/gemma-4-31b) 和 [Qwen3.8](/models/qwen3-8-27b)——骨架都是 LLaMA 配方（外加各自的改进）。读懂它，等于拿到了读所有现代模型卡片的钥匙：对照表里的 RMSNorm、SwiGLU、RoPE、GQA，全部在三代 LLaMA 技术报告里定型。
:::

2023 年 2 月 Meta 放出 LLaMA 权重后，"现代 Transformer 的默认配方"就此定型。它的贡献不是发明新机制——RMSNorm、SwiGLU、RoPE 早在 2019–2021 年的论文里就已存在，Google 自家的 PaLM 也已经用上了同款组合——而是**用一份 65B 的消融证明：这套组合就是性价比最高的底座**，并且把权重交到了所有人手上。

三代报告各回答一个问题：

- **LLaMA-1**：这套配方值不值得全行业抄？（值得）
- **Llama 2**：底座之上还要补什么？（商用授权 + RLHF 对齐）
- **Llama 3**：配方定型之后，提升靠什么？（**数据重于架构**）

## 三代演进表

| 模型 | 时间 | 尺寸 | 上下文 | 训练数据 | 关键变化 |
| --- | --- | --- | --- | --- | --- |
| LLaMA-1 | 2023-02 | 7 / 13 / 33 / 65B | 2048 | 1.0–1.4T tokens | 默认配方定型，65B 与 Chinchilla-70B / PaLM-540B 同台 |
| Llama 2 | 2023-07 | 7 / 13 / 70B | 4096 | 2T tokens | 上下文翻倍；70B 引入 **GQA**；首个**可商用**授权 + RLHF chat 版 |
| Llama 3 | 2024-04 | 8 / 70B | 8K | **15T tokens** | **GQA 全系标配**；词表 32K → 128K；8B 用 tied embeddings |
| Llama 3.1 | 2024-07 | +405B | **128K** | 15T tokens | RoPE 缩放拉长上下文；405B 第一次让开源摸到闭源旗舰水平 |
| Llama 3.2 | 2024-09 | 1 / 3 / 11 / 90B | 128K | — | 补**视觉**（11B/90B）与**端侧**（1B/3B，tied embeddings） |
| Llama 3.3 | 2024-12 | 70B | 128K | — | 只改后训练：70B 达到 405B 同级质量 |

（2025 年之后 Llama 4 的失速与 Muse 接棒见 [Meta 演进路径](/models/meta)。）

## 配方不是发明，是验收

四件套零件的出厂时间都比 LLaMA 早：

| 零件 | 出处 | 到 LLaMA 时的状态 |
| --- | --- | --- |
| RMSNorm | Zhang & Sennrich, 2019（NeurIPS） | 已有采用，但没成为默认 |
| SwiGLU | Shazeer, 2020《GLU Variants Improve Transformer》 | 纯经验报告："GLU 变体都更好，原因不明" |
| RoPE | Su et al., 2021 RoFormer | 中文社区验证充分，主流模型未跟进 |
| 全线去 bias | GPT-2 局部尝试 / PaLM 2022 全线采用 | 跟着 PaLM 走 |

值得记一笔的是 **PaLM（2022-04）**：540B 的它已经用了 RMSNorm + SwiGLU + RoPE + 无 bias 的同款组合——只是闭源，外界只能隔着技术报告看。LLaMA 做的是 PaLM 没做的三件事：**补齐消融证据**（在 7B–65B 全尺寸上验证组合最优）、**公开完整训练账单**（数据配比、超参、GPU 时）、**开放权重**。配方是 PaLM 先验过一遍的，"成为默认"是 LLaMA 完成的。

## LLaMA-1（2023-02）：用 65B 把配方钉死

### 规格表

| | 7B | 13B | 33B | 65B |
| --- | --- | --- | --- | --- |
| 层数 | 32 | 40 | 60 | 80 |
| 宽度 | 4096 | 5120 | 6656 | 8192 |
| 注意力头 | 32 | 40 | 52 | 64 |
| FFN 隐层 | 11008 | 13824 | 17920 | 22016 |
| 训练 tokens | 1.0T | 1.0T | 1.4T | 1.4T |

FFN 隐层不是 4× 宽度，而是 4× 宽度的 **2/3**——这是 SwiGLU 的配套约定（下文）。

### 四件套逐个拆

**1. RMSNorm（Pre-Norm）**

LayerNorm 对每个 token 做三件事——减均值、除标准差、再用可学习的缩放平移拉回来；RMSNorm 砍掉均值中心化，只除均方根：

$$
\mathrm{RMS}(x)=\sqrt{\tfrac{1}{d}\textstyle\sum_i x_i^2},\qquad
y=\frac{x}{\mathrm{RMS}(x)}\cdot g
$$

少一次统计、少一份参数（平移 β 没了），稳定性不损失——**省掉的东西没有换来质量下降**，这正是它进默认配方的原因。位置沿用 GPT-2 起的 Pre-Norm 布局（子层输入侧，出处见 [GPT-3 篇](/models/openai/gpt3-incontext)），深网络梯度更稳。

**2. SwiGLU 激活**

把 FFN 的 `x·W₁` 过 ReLU 换成门控双线性：

$$
\mathrm{FFN}(x)=W_2\,\big(\mathrm{SiLU}(W_1 x)\odot W_3 x\big)
$$

一份数据两路投影：一路过 SiLU 当"门"，一路直通当"内容"，逐元素相乘后再融合。经验上同等参数量下质量更好，Shazeer 原文坦承"讲不出为什么，但它就是好"。代价是多一份 $W_3$，所以隐层维度取 $2/3\times 4d$（再对齐到 256 的倍数：4096 → 11008），让参数量与 4× ReLU 版持平。

**3. RoPE 旋转位置编码**

把位置信息以旋转矩阵的形式注入 Q/K：每个头内把 $d_{head}$ 维两两配对，第 $i$ 对按位置 $m$ 旋转 $m\theta_i$，Q·K 点积里只剩下相对位置差。绝对位置向量没了，天然带相对位置性质，且**支持事后外推/插值**——GPT-3 时代"上下文锁死 2048"的问题由此解封。LLaMA-1 自己只训到 2048，但选了 RoPE 就等于给后来的上下文之战埋好了插座；Llama 3.1 的 8K→128K 就是 RoPE 缩放（旋转机制、频谱与 p-RoPE、YaRN 的完整讲解见 [RoPE 基础篇](/llm-basics/rope)）。

**4. 全线性层去 bias**

注意力投影和 FFN 全部不带偏置项。省的参数不到 0.1%，真正的收益是对量化更友好（bias 的动态范围和权重不一致，int8 量化时要单独伺候），几乎零损失。

对照 [GPT-3](/models/openai/gpt3-incontext) 的两个改造点——位置编码（绝对 → RoPE）与归一化（LayerNorm → RMSNorm）——都在这四件套里换了新零件。

### 训练账单

LLaMA 报告把训练细节写得很全，这份"账单"此后被各家报告反复抄写：

| 项目 | 配置 |
| --- | --- |
| 数据配比 | CommonCrawl 67% · C4 15% · GitHub 4.5% · Wikipedia 4.5% · Books 4.5% · ArXiv 2.5% · StackExchange 2% |
| 清洗 | CCNet 管线 + 行级去重 + fasttext 质量过滤 |
| 分词器 | SentencePiece BPE，**32K 词表**，数字逐位拆分 + 字节回退 |
| 优化器 | AdamW（β₁=0.9，β₂=0.95），cosine 退火至峰值 LR 的 10% |
| 正则 | warmup 2000 步，weight decay 0.1，梯度裁剪 1.0，**无 dropout** |
| 算力 | 65B：2048 张 A100-80GB × 约 21 天（百万 GPU 时量级） |

两个被低估的细节：

- **数字逐位拆分**：把 2023 拆成 4 个 token。词表省了，算术反而更稳——后来的主流分词器都抄了这一手；
- **单 epoch 训练**：1T+ tokens 只过一遍，所以不需要 dropout，还省了对应显存与计算。这个"数据奢侈到只过一遍"的状态，到 Llama 3 时代升级成数据工程的重头戏（下文）。

### 战绩与引爆

- **LLaMA-13B 在多数基准上赢 GPT-3-175B**——小 10 倍，数据多 3 倍。"更小模型 + 更多数据"第一次正面压过"更大模型 + 更少数据"，标题里的 *Open and Efficient* 说的就是这件事；
- LLaMA-65B 与 Chinchilla-70B、PaLM-540B 同台（MMLU 63.4%）；
- **2023 年 3 月权重泄露**到种子网络，Meta 没有收回，反而在 7 月顺势放出可商用的 Llama 2。泄露后的三个月里：llama.cpp（3 月，CPU 上跑量化）→ Stanford Alpaca（52K 指令微调 7B，成本几百美元）→ Vicuna——**"权重可下载"长出了整个开源微调生态**。

## Llama 2（2023-07）：商用授权与对齐补课

架构 diff 很小，重心在两件架构之外的事上。

### 架构：只有两处改动

| 项目 | 内容 |
| --- | --- |
| 上下文 | 2048 → **4096**（RoPE 直接顶住，配方的价值第一次兑现） |
| 70B 用 **GQA** | 64 个 Q 头共享 **8 组** K/V 头（[GQA 论文](https://arxiv.org/abs/2305.13245) 2023-05 刚出，Meta 立刻跟进） |
| 其他 | 7/13B 配方维持不变 |

（还有个训完没发的 34B——报告口径是未达标。）

**GQA 的账**：自回归解码的大头是 KV cache，每 token 要缓存 $2 \times L \times n_{kv} \times d_{head}$ 个元素。70B 若用 MHA 是 $2\times 80\times 64\times 128 \approx 1.31M$ 元素/token，缩到 8 组后**只有 1/8**——bf16 下约 320 KB/token，8K 上下文单条序列就是 2.6 GB。质量上 GQA 论文验证过与 MHA 持平（从 MHA checkpoint 续训约 5% 算力即可转换）。这是"**推理成本的大头在 KV cache，不在参数量**"的第一次公开示范，[Mistral](/models/mistral) 随即把它下放到 7B——证明小模型也该用。

### 对齐：第一份写全的 RLHF 管线

Llama 2-Chat 的报告花了和预训练同样的篇幅讲对齐，这也是它最大的文档价值——此前没有人把 RLHF 工程细节写全过：

1. **SFT 从严**：只收几万条高质量对话，报告明确"质量 > 数量"（对比 Alpaca 式的大规模弱标注）；
2. **偏好标注按周迭代**：同一条 prompt 采 4 个回答做两两比较，累计百万级标注；帮助性与安全性**分开打分、各训一个 reward model**；
3. **拒绝采样 + PPO**：离线 rejection sampling 给全体模型用，PPO 补在线优化；奖励模型逐批重训、模型逐轮升级；
4. **安全专项**：数百人红队、安全专用 system prompt、Ghost Attention（把首轮指令"幽灵般"带进后续轮次的训练目标，治多轮对话的指令遗忘）。

效果口径：70B chat 版人工评测对 ChatGPT（3 月版）36% 胜 / 31.5% 平。放权重 + 放方法，行业第一次拿到"对齐一个 chat 模型"的全套参考实现（后训练方法体系见 [微调与对齐](/llm-training/fine-tuning/overview)）。Meta 自己也延续这条线：Code Llama（2023-08，7–70B）把配方带进代码域。

### 授权：可商用但不"开源"

Llama 2 Community License 允许商用，但带两个尾巴：月活超 **7 亿**要另行授权；衍生品命名必须带 "Llama"。这正是它引爆生态的原因——对比 LLaMA-1 的研究许可，企业第一次能合法拿权重做产品。代价是定义之争：OSI 至今不认它是开源（2024 年的开源 AI 定义明确排除），"open weights" 这个词因此流行——**权重开放 ≠ 许可开放**。

## Llama 3（2024）：数据重于架构

### 架构 diff：其实很小

Herd of Models 报告里，LLaMA-1 → Llama 3 的架构改动一共四条：

| 改动 | 内容 | 动机 |
| --- | --- | --- |
| GQA 全系 | 8/70/405B 全部 8 组 KV 头 | 70B 特供 → 全系标配（KV cache 账对小模型同样成立） |
| 词表 32K → **128K** | tiktoken BPE，压缩率提升（多语言尤甚） | 成本按 token 结账，同等内容更少 token |
| 8B 用 tied embeddings | 输入/输出共享矩阵（省约 0.5B 参数） | 小模型 embedding 占比过高，共享近无损 |
| RoPE base θ 10000 → **500000**（3.1） | 配合 8 倍 rope scaling | 撑 128K 上下文 |

规格：8B = 32 层 / 4096 宽 / 32 头；70B = 80 层 / 8192 / 64 头；405B = **126 层 / 16384 / 128 头**；FFN 隐层 14336 / 28672 / 53248，全系 8 组 KV 头。四件套原封未动——**骨架自 2023 年 2 月起就没有再变过**。

### 15T tokens 的数据工程

真正的跨越在数据：**15T tokens，约为 Llama 2 的 7.5 倍、Chinchilla 最优配比（8B 约 0.16T）的近百倍**。报告里数据章节的篇幅第一次压过架构章节：

- **三级去重**：URL 级、文档级、行级；
- **启发式过滤 + 模型打分**：规则先筛，再用分类器（含以 Llama 2 蒸馏的快慢两代）给质量打分；
- **PII 清洗**与安全过滤；
- **配比不拍脑袋**：训几百个小模型、拟合 IsoFLOPs 曲线外推最优配比，再用三类证据交叉验证（scaling law 预测、下游基准外推、人类专家判断），把预测误差砍半。

配比本身至今未公开——数据重于架构的另一面，是**数据保密重于架构公开**。

### 过度训练的经济学

Chinchilla 说 compute-optimal 是每参数约 20 tokens；Llama 3 的立场是：**那是训练成本最优，不是总成本最优**。8B 按配比只该喂 0.16T，实际喂了 15T——多花的训练算力，换来每 token 推理成本的下降；部署量够大时这笔账成立。"推理成本敏感时过度训练小模型"的路线至此成为行业共识（取舍分析见 [Scaling Law](/llm-basics/scaling-law)）。405B 则反过来训在 compute-optimal 附近——大模型没人过度训练，训练本身已经贵到极限。

### 405B：开源第一次摸到闭源旗舰

- **16,384 张 H100**，总计约 3900 万 GPU 时，MFU 38–43%；
- **FP8 混合精度**第一次大规模进预训练（多数矩阵乘走 FP8，细粒度缩放保精度）；
- **上下文并行**（CP）进入并行组合：流水线 + 上下文 + 数据三维切分，128K 长序列的激活才放得下；
- **分阶段拉长上下文**：预训练末段分 6 个阶段把 8K 逐步拉到 128K，RoPE 缩放同步调整；
- 效果：多数基准与 GPT-4 / Claude 3.5 Sonnet 同档——开源与闭源旗舰的差距第一次缩到"可忽略"。

### 后训练换挡：PPO → DPO

Llama 3 的对齐放弃了 PPO，改为 **SFT + 拒绝采样 + DPO**，共 6 轮迭代。DPO 把"奖励模型 + 在线强化学习"两步合成一步、直接在偏好对上优化，工程上更稳更省（拒绝采样仍在用奖励模型）。这条简化路线随后被大部分开源模型采纳——对齐方法的选择标准开始向"能复现"倾斜。

### 2024 年的收尾三连

- **3.1**（07 月）：405B + 全系 128K，附送 Llama Guard 3 等安全工具链；
- **3.2**（09 月）：11B/90B 补视觉（图像编码器 + 交叉注意力适配），1B/3B 面向端侧（tied embeddings，128K）；
- **3.3**（12 月）：不动预训练、只改后训练，70B 做到 405B 同级质量——**同底座靠后训练涨分**从此成为显学。

## 为什么它成了"默认底座"

1. **配方可复制**：四件套全是公开论文里的现成零件，小团队也能照单抓药——Alpaca 用几百美元就复现出"指令版"；
2. **权重可下载**：LLaMA-1 泄露即爆火、Llama 2 商用授权——生态围绕权重长出来；
3. **尺寸梯度合理**：7/13/70B（后为 1/3/8/70/405B）覆盖端侧到多机，微调、量化、蒸馏各有起点；
4. **文档够细**：数据配比、超参、GPU 时、RLHF 流程全公开，后来者的报告可以逐项对照；
5. **工具链长在自己身上**：llama.cpp/GGUF 量化、vLLM 服务化、LoRA 微调脚本，全部以 LLaMA 权重格式为事实标准。

于是出现了一个稳定句式：2026 年读各家技术报告时，"**与 LLaMA 的差异**"至今仍是标准的描述框架——比如 [Qwen3.8 的 GDN 层](/models/qwen3-8-27b)会被描述为"把其中 N 层注意力换成线性注意力"。架构同质化之后，差异化整体搬到了**数据与后训练**上。

## 遗产

- **骨架的胜利**：[Mistral](/models/mistral)（GQA + 滑窗）、[Gemma](/models/gemma-4-31b)、[Qwen](/models/qwen3-8-27b)、[DeepSeek](/models/deepseek/deepseek-v2-v3) 的技术报告全在"LLaMA 骨架 + 局部改装"的框架里写作；
- **上下文之战**：LLaMA 选的 RoPE 是后来 8K → 128K → 1M 全部外推工程的插座（见 [RoPE 篇](/llm-basics/rope)）；
- **开源的定义之争**：Llama 2 的"可商用但带尾巴"划分出 open weights 与 open source 两条线；
- **Llama 线自己的结局**：Llama 4（MoE + 原生多模态）口碑失速，2026 年 4 月 Llama 线停更、Muse 家族接棒——配方还在，品牌没了（详见 [Meta 演进路径](/models/meta)）。

## 原文

**三代报告**

- Touvron et al., [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)（2023-02）
- Touvron et al., [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)（2023-07）
- Grattafiori et al., [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（2024-07）

**四件套零件出处**

- Zhang & Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)（NeurIPS 2019）
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)（2020）
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)（2021）
- Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)（2023）
- Chowdhery et al., [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)（2022）
