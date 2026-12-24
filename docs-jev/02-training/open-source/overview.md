---
slug: /open-source/overview
sidebar_position: 1
title: 开源复现综述
description: 自己训练一个 Jev 式模型：17 个公开方案的全景对照（Karpo、GLiDE、Sieve、Strands、Kev、Clef、JEV-9B、Lev、Laya、Nimble 等），按四条训练路线分类并附 Decision Index 榜单排名
keywords: [Jev 开源复现, Jev Decision Index, 决策模型排名, Brier score, ECE, 温度缩放, RLCD, 权重平均, 蒸馏]
---

# 开源复现综述

Jev 的训练细节没有公开，但开源社区在几个月里给出了**十几个完整可复现**的配方。把它们并排看，会发现一条共同的主干，差异只在几个关键选择上。

本页是综述：榜单排名、共同配方、按训练路线分组的全景对照、模型选型建议、数据构造与评测方法、常见坑。**每个模型的详细训练方案，见「训练路线」下的四个子章节**；想直接动手，跳到[三条动手路线](#三条动手路线)。

## 先认识榜单：Jev Decision Index 是什么

开源复现很多，但比较它们需要一把统一的尺子——[Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index)（[源码与评测脚本](https://github.com/apolinario/decision-index)）。它不是 TypeSafe 官方评测，而是社区维护的公开榜单：把各个开源复现（以及 Jev 本尊作为参照线）放到**同一套冻结题集**上，用**同一个决策任务接口**打分，最后折算成一个可比较的总分。

| 维度 | Decision Index 的做法 |
| --- | --- |
| 评测对象 | 对类型化问题做决策的模型：选选项、分类、路由、排序、输出概率；开源复现与 Jev 本尊同榜 |
| 题集 | 一套冻结的评测请求集（保留 Jev 官方评测的请求与选项），所有参赛者面对完全相同的输入；Jev 的答案记录一次、不重跑 |
| 能力域 | 5 个加权领域：知识推理 25.85%、语言理解 25.85%、检索与分类 20.02%、工具与自动化 18.28%、艺术与人类偏好 10% |
| 两个分数 | **Full** 是主排名：60% 同技能私测 + 40% 新领域私测，再统一映射到公开量纲；**Public** 只算公开基准，0.4 起单独展示、不计入 Full |
| 并列规则 | 与组内第一名分差不超过 0.9 分的模型共享排位 `=N`（约等于同一类题换一批样本时的噪声带） |

### 它怎么评测

1. **冻结同一套题。** 公开面板有 37 个静态 benchmark（另有一组只用于 Jev 的校准补充），题目、选项、顺序和哈希都固定；所有模型跑的是与 Jev 相同的请求和选项集，不能裁剪题目或选项。
2. **每个 benchmark 用自己的主指标，再统一换算。** 有的看准确率，有的看 nDCG、macro-F1 或 Brier；越低越好的指标先按基线翻转，然后做机会校正：
   $$
   \text{skill} = \operatorname{clip}\!\left(\frac{s - \text{chance}}{1 - \text{chance}},\,0,\,1\right)
   $$
   随机猜是 0，满分是 1；同一 benchmark 有多个子赛道时等权平均。两步拆开看：

   - **基线翻转**：越低越好的指标（Brier）先镜像成"越高越好"，$s' = 1 - s$——Brier 0（完美）翻成 1、最差翻成 0；机会水平跟着翻，二分类 Brier 的 chance 0.25 → 0.75。翻完之后所有指标都在 $[0,1]$、方向一致，才能套同一条公式。
   - **机会校正**：减 chance 扣掉"瞎猜也能拿到的底分"，除以 $1 - \text{chance}$ 把剩余空间拉回 $0 \to 1$；clip 把比瞎猜还差的负分截成 0——低于机会水平就是"没有技能"，与第 4 条"失败记 0 分"的口径一致。各指标的 chance：accuracy 按 $1/k$（$k$ 为选项数）、macro-F1 按 $1/C$（$C$ 为均衡类数）、nDCG 按随机排列的期望值、Brier 翻转后取 0.75。

   两个算例：四选一 accuracy 60% → $(0.60-0.25)/0.75 \approx 0.47$，原始 60 分里有 25 分是闭眼猜的；二分类 Brier 0.15 → 翻转得 0.85，$(0.85-0.75)/0.25 = 0.40$，等价于 $1 - \text{Brier}/0.25$（经典 Brier Skill Score 形式）。绕这两步的目的：统一后每个 benchmark 上"瞎猜 = 0、完美 = 1"，领域加权才不会被高底分的题（二分题底分 50%）虚增，也不被 Brier 这类低好指标反向拖垮。
3. **领域内加权，再跨领域加权。** skill 算出来之后分层汇总，对应榜单上的两个分数：

   - **① benchmark → 领域分。** 每个领域内，标星的核心 benchmark 权重 1.2、其余 1.0，加权平均成一个 0–1 的领域分；五个领域各得一个。
   - **② 领域分 → Public 指数。** 五个领域分按上表的领域权重加权平均，再 ×100 折成百分制。Public **只由公开面板的 37 个 benchmark 算出**，单独展示、不计入主排名——题集是公开的，对着题针对性优化有效，所以只当参考线。
   - **③ 私测 → Full 分（主排名）。** Full 一道公开题都不用：**同技能私测占 60%**——仍是这五个能力域，但换一批未公开的冻结题；**新领域私测占 40%**——干脆是公开面板没覆盖的新能力域。两部分各自折算后按 60/40 合成 Full。
   - **私测分怎么折算？** 私测题和公开题难度不同，裸分不可比，于是拿**未微调的基座模型**当锚：让它在公开面板和两套私测集上各跑一遍，用它在两边的分差校准难度差，把私测分平移到公开量纲。基座没有任何微调痕迹，谁的训练若只是拟合了公开题，一上私测就现形——这就是"防止只对公开题刷分"。

   记住一句就够：**领域分是原料，Public 是公开题上的参考分，Full 是私测题上的主排名**——排名看 Full，Public 用来对照。
4. **覆盖率和失败都算分。** 没答、拒答、报错、上下文装不下，一律记 0 分；同一道题关联的多个请求必须全部成功；不截断、不剪枝选项、不针对正确性重试、保留模型自己的弃权。只有完整跑完的提交才进榜，模型只以一个最终配置出现。
5. **延迟单独报，不进总分。** 延迟在专门的 750 条分层样本上单进程实测，和评分运行分开记录；榜单是冻结面板上的点估计，不同版本（如 0.3 与 0.4.1）不能直接互比。

下面的排名就是按这套口径算出来的；原始请求、响应、脚本和每个 benchmark 的规则都在榜单仓库里公开，可以复算。

## 榜单排名：Jev Decision Index 0.4.1

下表为 **0.4.1 面板**（数据生成于 2026-12-12，共 383 个上榜条目；参照线 **Jev 1.14.0 本尊排在 =14**），只列本站收录的 17 个方案：

| 排名 | 模型 | 训练路线 | Full | Public |
| --- | --- | --- | --- | --- |
| **=2** | [Karpo Decision 31B](./rlcd/karpo-decision-31b.md) | RLCD 与强化学习 | 73.86 | 75.05 |
| **=2** | [GLiDE 27B](./distilled/glide.md) | 蒸馏 | 73.37 | 72.49 |
| **=2** | [kudhab](./distilled/kudhab.md) | 蒸馏 | 73.04 | 73.96 |
| **=3** | [Strands Decider v2 31B](./supervised/strands-decider-v2.md) | 监督微调 | 72.12 | 71.45 |
| **=3** | [FlexDM-LoRA v2.1](./calibrated/flexdm.md) | 校准项与混合目标 | 71.61 | 68.99 |
| **=3** | [Sieve-31B-v4](./calibrated/sieve-31b-v4.md) | 校准项与混合目标 | 71.52 | 72.01 |
| **=5** | [Nimble v4.1 Max（27B）](./supervised/nimble.md) | 监督微调 | 70.03 | 72.74 |
| **=7** | AutoTrust-JEV-27B v1.1（详见 [JEV-9B](./distilled/autotrust-decider-mini-9b.md) 页） | 蒸馏 | 67.95 | 67.32 |
| **=7** | [Perplexity Decider v1.3](./distilled/perplexity-decider.md) | 蒸馏 | 67.67 | 69.72 |
| **=7** | [FlexDM（纯推理）](./calibrated/flexdm.md) | 校准项与混合目标 | 67.56 | 63.63 |
| **=11** | [Jebadiah 27B v2.1](./supervised/jebadiah.md) | 监督微调 | 64.40 | 60.46 |
| **=15** | [Kev 27B](./supervised/kev.md) | 监督微调 | 59.56 | 56.69 |
| **=16** | [RSI-Jev v6.1-VL-27B](./rlcd/rsi-jev.md) | RLCD 与强化学习 | 58.60 | 65.64 |
| **=19** | [Clef](./rlcd/clef.md) | RLCD 与强化学习 | 54.92 | 61.71 |
| **=32** | [JEV-9B](./distilled/autotrust-decider-mini-9b.md) | 蒸馏 | 42.15 | 43.28 |
| **=38** | [Lev（reflex-4b）](./calibrated/lev.md) | 校准项与混合目标 | 35.47 | 39.20 |
| **=62** | [Laya](./rlcd/laya.md) | RLCD 与强化学习 | 9.21 | 6.19 |
| 未上榜 | [AutoJev-27B](./supervised/autojev.md)、[OpenJev](./supervised/openjev.md) | 监督微调 | — | — |

读榜时注意四件事：

1. **并列 =1 的两个模型不是本站收录的**——REAX 1.4（74.78）和 Duumvir Decider（74.31）暂无公开训练细节，所以没有独立子章节；Jev 1.14 本尊（60.24）排在 =14。
2. **并列带 =2 是本站三强**：Karpo（RLCD）与 GLiDE、kudhab（蒸馏）共享同一排位；=3 组里监督微调的 Strands 与校准项路线的 FlexDM-LoRA、Sieve 同榜——四条路线在头部都有代表，路线没有绝对优劣，规模与数据量才更关键。
3. **JEV-9B 的 =32 是"像老师"的代价**：它学的是 Jev 1.13 的分布（含其偏差），同项目的 JEV-27B v1.1 排 =7。
4. **Laya 的 =62 不是项目失败**：它是 395M 的 encoder，和 31B 级模型同榜；论性价比（2×T4 可训、32.8ms 延迟）仍是独一档。

## 共同配方：五步

```text
① 选骨干      一个现成的预训练模型（Qwen / Gemma / BERT 系）
② 改输出      决策头 / readout / pointer head，或直接用 label token 的 logits
③ 造数据      state + 问题 + 已知结果（硬标签，或一组概率 / 老师分布）
④ 训练        让预测分布逼近真实结果，并惩罚"过度自信"
⑤ 校准与评测  拟合温度；准确率、Brier、ECE 一起看
```

对照[训练原理](../training-pipeline.md)里的 Jev 五步：第 ① 步对应"后训练"，第 ② 步对应"改造输出路径"，第 ③④ 步对应"合成数据 + RLCD"。

## 全景对照：四条训练路线

17 个公开方案，按**训练目标怎么定**分成四条路线；每组内按榜单排名从高到低排列，与本站「训练路线」子章节一一对应：

### 路线一：监督微调——纯交叉熵 + 温度校准

用交叉熵把答案 logits 逼近正确标签，训练后拟合温度补校准。最简单、最便宜，也是入门首选。

| 排名 | 模型 | 团队 / 作者 | 基座 | 方法 | 校准 | Full / Public |
| --- | --- | --- | --- | --- | --- | --- |
| **=3** | [Strands Decider v2](./supervised/strands-decider-v2.md) | AWS | Gemma 4（E2B–31B） | 17.5M 样本 CE + LoRA r64 | 3-seed 平均 + 温度 | 72.12 / 71.45 |
| **=5** | [Nimble](./supervised/nimble.md) | Bespoke Labs | Qwen3.5-9B | 2,676 条对比对 + CE | 单温度 2.179 | 70.03 / 72.74 |
| **=11** | [Jebadiah](./supervised/jebadiah.md) | AINode | Qwen3.5/3.8 chat | LoRA r16 label-CE + ordinal kernel | 每题型温度 | 64.40 / 60.46 |
| **=15** | [Kev](./supervised/kev.md) | Jared Palmer | Qwen3.5/3.8（0.8B–27B） | LoRA r16 + pointer head CE | 每检查点一个温度 | 59.56 / 56.69 |
| 未上榜 | [AutoJev-27B](./supervised/autojev.md) | denis-pplx | Qwen3.8-27B | 自主 agent 全参 SFT | 标量温度 | — |
| 未上榜 | [OpenJev](./supervised/openjev.md) | Loop | Qwen3.8-27B | LoRA 微调（5 天 7 版） | 未披露 | — |

### 路线二：校准项与混合目标

在交叉熵之外，把 Brier / ordinal / KL 这类**校准项直接写进损失**，让"诚实"成为训练目标的一部分，而不是事后补丁。

| 排名 | 模型 | 团队 / 作者 | 基座 | 损失 | 校准 | Full / Public |
| --- | --- | --- | --- | --- | --- | --- |
| **=3** | [FlexDM / FlexDM-LoRA](./calibrated/flexdm.md) | Hyunjae Cheon | gemma-4-31B-it | CE + KL + 0.3×Brier（teacher 是冻结基座自己） | 按选项数的温度公式 | 71.61 / 68.99 |
| **=3** | [Sieve-31B-v4](./calibrated/sieve-31b-v4.md) | Sthānika AI | Gemma 4 31B | 全参 CE + 0.3×Brier + Stage-2 LoRA | 全局 + 22 类温度 | 71.52 / 72.01 |
| **=38** | [Lev](./calibrated/lev.md) | Interfaze AI | Qwen3.5-4B instruct | CE + 0.5×Brier + 0.25×ordinal | 分桶温度 | 35.47 / 39.20 |

### 路线三：蒸馏——从老师分布学习

拿老师（闭源模型、更强开源模型、或推理版教师）的**完整输出分布**当软标签。能白拿老师的校准，但学生越不过老师。

| 排名 | 模型 | 团队 / 作者 | 老师 → 学生 | 损失 | Full / Public |
| --- | --- | --- | --- | --- | --- |
| **=2** | [GLiDE](./distilled/glide.md) | Fastino Labs（论文） | 推理教师（思考后作答）→ Qwen3.8-27B | 0.3×CE + 0.7×KL，多教师 pooling | 73.37 / 72.49 |
| **=2** | [kudhab](./distilled/kudhab.md) | plantwaterer | Karpo Decision 31B → Gemma 4 31B merge | 两阶段纯 KL | 73.04 / 73.96 |
| **=7** | [Perplexity Decider](./distilled/perplexity-decider.md) | Perplexity | 27B → flash（Qwen3.5-4B） | 未完整公开 | 67.67 / 69.72 |
| **=32** | [JEV-9B](./distilled/autotrust-decider-mini-9b.md) | AutoTrust | Jev 1.13 → Qwen3.5-9B（冻结骨干） | KL + 0.5×RPS | 42.15 / 43.28 |

### 路线四：RLCD 与强化学习

不直接拟合标签，而是用**恰当评分规则做奖励**跑策略梯度（或作为次级目标）——这是最接近 TypeSafe 官方"RLCD"说法的一派。Karpo 与 RSI-Jev 走得更远，把整个训练流程包进了 RSI 自我改进循环（方法论详见实践组末尾的[自我改进循环与研究自动化](./rsi-loops.md)）。

| 排名 | 模型 | 团队 / 作者 | 基座 | RL 做法 | Full / Public |
| --- | --- | --- | --- | --- | --- |
| **=2** | [Karpo Decision 31B](./rlcd/karpo-decision-31b.md) | Karpo Research | Gemma 4 31B | RSI 循环：RLCD（proper scoring rule 奖励）+ Model Fusion | 73.86 / 75.05 |
| **=16** | [RSI-Jev](./rlcd/rsi-jev.md) | Shanghua Gao | Qwen3.5/3.8 系列 | 自动研究循环：NDCG@5 rerank reward + KL anchor | 58.60 / 65.64 |
| **=19** | [Clef / Clef-flash](./rlcd/clef.md) | Cloudflare | Qwen3.8-27B / 3.5-9B（冻结） | LS-CE + Brier 为主，**RLCD 作次级目标** | 54.92 / 61.71 |
| **=62** | [Laya](./rlcd/laya.md) | Convai Innovations | ModernBERT（150M–421M） | 加噪 logits + REINFORCE（GRPO 风格），奖励是恰当评分规则 | 9.21 / 6.19 |

:::note[关于排名数字]
不同面板版本（0.3 / 0.4.1）不可直接互比，各模型自报的数字也可能与本板不同（如 Karpo 自报发布时 Full 73.9 排第 1；现榜 REAX、Duumvir 与它分差落在并列带之外，它退居 =2 组）。
:::

## 模型怎么选：官方 Jev 还是开源替代

如果不想自己训，只想要一个能用的模型，可以先在官方 Jev 和下面五款接口兼容的开源模型之间选。它们大多实现了 Jev 的请求与响应格式，把 TypeSafe SDK 的 `base_url` 指过去即可；各自的安装与启动命令见对应的模型子页。

| 模型 | 出品方 | 基座 / 规模 | 许可证 | 定位 |
| --- | --- | --- | --- | --- |
| [Clef / Clef-flash](./rlcd/clef.md) | Cloudflare | Qwen3.8-27B / Qwen3.5-9B | Apache-2.0 | 大厂出品，支持图片，64k 上下文 |
| [Kev](./supervised/kev.md) | Jared Palmer | Qwen3.5、Qwen3.8，0.8B / 4B / 9B / 27B | Apache-2.0 | 最适合自己训练和微调，训练代码全开 |
| [Lev](./calibrated/lev.md) | Interfaze AI | Qwen3.5-4B | Apache-2.0 | 轻量，校准做得细致 |
| [Laya](./rlcd/laya.md) | Convai Innovations | ModernBERT-large，421M | Apache-2.0 | 极小的编码器方案，延迟最低 |
| [OpenJev](./supervised/openjev.md) | OpenJev 项目 | Qwen 系，27B | 权重 CC BY-NC 4.0（非商用） | 接口兼容，但权重限制商用 |

另有几款**接口不兼容但值得知道**的模型与工具：蒸馏自 Jev 的 [JEV-9B](./distilled/autotrust-decider-mini-9b.md)、主打对比数据的 [Nimble](./supervised/nimble.md)、把嵌入模型变成决策模型的工具包 JevEmbed，以及教学级的 NanoJev，详见对应路线章节或文末的[延伸阅读](#延伸阅读)。

| 你的情况 | 建议 |
| --- | --- |
| 想最快用上，不想管运维 | 官方 Jev。生产环境钉住 `jev-1.16.0`（LTSafe）或 `jev-1.14.0`；版本与计费见[官方文档](https://docs.typesafe.ai/models) |
| 数据不能出内网，想要接近 Jev 的质量 | Clef（27B）或 Kev-27B（需 80 GB 显存）；显存有限选 Clef-flash（9B）或 Kev-9B |
| 一张消费级显卡，或者 Mac | Kev-4B（官方推荐的起点），或 Lev（4B） |
| 延迟极度敏感，可以牺牲一些质量 | Laya（421M） |
| 要在自己的数据上微调 | Kev（官方微调流程，训练代码全开），或 Clef（Cloudflare 的 RL 微调服务） |
| 想研究训练方法、从头训练 | Kev（完整训练代码与冻结的评测集）、Laya（RLCD 风格的训练脚本）、JevEmbed（从数据合成到评测的工具链） |
| 想复刻 Jev 的行为 | JEV-9B（蒸馏自 Jev 1.13） |

:::tip[无论选哪个，上线前在自己的数据上验证]
- 准确率之外，**一定要看校准**：Brier 分数、ECE。"答对多少"和"知道自己什么时候不对"是两件事。
- 测**选项顺序敏感性**：把 Choice 的选项打乱再问一遍。
- 测**问题隔离**：同一次请求里，别的问题不应改变某个问题的答案。
- 测**长文档**和"不可知"问题上的过度自信，并算上 GPU、运维、延迟在内的总成本。
:::

## 从对照里能读出什么

1. **损失两派的分野，就是路线一和路线二的分野。** Lev 的训练文档说得很直接："交叉熵只优化 argmax，容忍过度自信"。路线一用温度事后补救，路线二把校准写进损失；而榜单前六名里的路线三、四（Karpo、GLiDE、kudhab）都把恰当评分规则 / KL 蒸馏直接放进训练目标，事后几乎不用再修。
2. **温度校准是全员的标配，而且越切越细。** 从单一标量（Nimble 的 T=2.179），到按题型分桶（Lev、Laya、Jebadiah），再到按"题型 × 选项数 × state 种类"分 22 类（Sieve）。Lev 的记录：拟合一个标量，ECE 从 0.43 降到约 0.08。
3. **"训练多少参数"开始分化。** 老一代配方把可训练参数压到极小（JEV-9B 0.5%、Lev 32.8M、Kev LoRA r16），知识主体留在冻结骨干里；新一代 27B/31B 级方案纷纷转向**全量微调**（Karpo、GLiDE、Sieve、AutoJev、Kev-27B）——代价从 1 GPU 小时涨到上千 GPU 小时。榜单前十五清一色是 27B+ 级模型；已知配方里数据最省的是 Nimble v4.1 Max——2,676 条对比对 + CE 做到 70.03（=5）。
4. **数据量从两千多条到一千七百多万条**，取决于目标：学会"按 schema 回答"几千条就够（Nimble 2,676 条），要追平 Jev 的广度就得多得多（Strands 17.5M、GLiDE 1.6M+ 题、Sieve 100 万条记录）。
5. **权重平均与多 seed 混合成了新标配。** Karpo 的 5-checkpoint soup、kudhab 的 4 学生平均、Sieve 的 0.35/0.35/0.30、Strands 的 3-seed 平均、Kev-27B v2 的 0.85/0.15、FlexDM 的双 seed LoRA 拼接、RSI-Jev 的两 LoRA 平均——几乎每个 2026 年 11 月后的方案都在用。**但平均会收缩 logits 导致欠自信，平均后必须重拟合温度**（RSI-Jev、FlexDM 的实测教训）。
6. **蒸馏已经形成链条。** Jev → JEV-9B（KL 0.019）；Karpo → kudhab（相关性 0.96，榜上 #6）；Perplexity 27B → flash；FlexDM 甚至拿**冻结的基座自己**当老师。蒸馏能白拿老师的校准，但学生越不过老师：JEV-9B 在独立人工标注基准上只有老师的 90%。

## 三条动手路线

### 路线 A：微调一个现成的开源模型

最实用，适合"我有一批自己的业务数据"。完整步骤（数据格式、训练命令、`--init_from` 的关键作用、能期待什么）见 **[Kev](./supervised/kev.md)**。一次 Kev-4B 训练在 H100 上约 1 美元。

### 路线 B：蒸馏 Jev

把 Jev 的输出分布当老师。代表是 **[JEV-9B](./distilled/autotrust-decider-mini-9b.md)**：KL 0.019、ECE 0.0007，但独立基准上只有老师的 90%。不调 API 的替代：[kudhab](./distilled/kudhab.md) 蒸馏开源的 Karpo——榜单 =2 组。

### 路线 C：从零训练，研究 RLCD 本身

想弄明白"RLCD 到底怎么运作"，看 **[Laya](./rlcd/laya.md)** 的 `rlcd_loss`：detach 的 logits 加噪 → 恰当评分规则打分作奖励 → REINFORCE（GRPO 风格基线）。工业界做法看 **[Clef](./rlcd/clef.md)**：标签平滑 CE + Brier 为主，RLCD 作次级目标；榜单天花板看 **[Karpo](./rlcd/karpo-decision-31b.md)**——RLCD + RSI + Model Fusion，与 GLiDE、kudhab 并列 =2。

:::tip[一个值得记住的对照实验]
datawhalechina 的 jev-cookbook 第十章用同一份数据、相同的切分和随机种子，对照了三种训练方式（单张 RTX 3090）：

| 方法 | 锁定测试集：交叉熵 / 准确率 |
| --- | --- |
| 基座（未微调） | 1.503 / 44.9%（dev 集） |
| 只训练决策头的监督训练 | 0.863 / 74.0% |
| LoRA 监督训练 | 0.939 / 82.4% |
| RLCD 式训练 | 1.945 / 82.6% |

RLCD 式的准确率最高，但交叉熵明显更差——它的概率输出和软标签匹配得并不好。作者的结论是：**不能只看准确率来判断概率质量。** 他们同时说明，这只是实验性实现，不是 Laya 上游 RLCD 的完整复现，且伪标签尚未经人工审核。
:::

## 决策数据怎么造

各家公开的数据构造方法，归纳起来有六种手法：

1. **对比对。** Nimble 的做法：写两条几乎一样的样例，只有一个相关事实不同，而这个不同正好翻转正确答案。总共只有 2,676 条，但每一条都逼模型关注真正起决定作用的那个细节。他们还做了一道"逐句删除"的检查，防止决定性证据从别处泄漏。
2. **排列增强。** Clef 对字段顺序、提示词、schema 结构做排列组合；Lev 在训练集里对选项做子采样、打乱，有时去掉描述；JEV-9B 对 30% 的样例做选项顺序增强；Sieve 做"none of the above"增强和无关干扰项。目的都是让模型不依赖某个固定的顺序——这也正好对应 Jev 被观察到的"偏向第一个选项"的问题。
3. **生成的规则与策略样例。** Kev 的训练集里有 896 条生成的策略样例，以及来自 60 种生成规则结构的 1,680 条样例——规则是事先写好的，答案由代码决定。
4. **弃权与"不可知"样例。** Lev 把一个问题和来自**另一个来源**的 `state` 配对，监督一个均匀分布，教模型在答不了时说"不知道"；RSI-Jev 用 "unknown" 数据把 ambiguous 场景从 0.679 提到 0.891。Kev 的评测集里专门有一批"决定性证据被删掉"的记录，用来看模型会不会硬答。
5. **软标签。** JEV-9B 用老师的完整分布而不是只取 argmax；GLiDE 混合"教师直答 + 思考后作答"两个分布。软标签保留了"次优选项有多接近"的信息。
6. **三分数据。** 训练集、校准集、测试集两两不相交，并且按来源分组隔离。Lev 的校准函数遇到名为测试集的切分会直接报错；Kev 的测试集每个发布版本只读一次。

## 指标与评测纪律怎么读

对决策模型，只报准确率是不够的。下面这几个指标要一起看：

| 指标 | 衡量什么 |
| --- | --- |
| 准确率 | 概率最高的那个答案对不对 |
| Brier 分数 | 预测分布离真相有多远，越低越好 |
| ECE | 置信度和准确率是否吻合 |
| 自动化率 | 在给定的错误预算下，能自动放行多少比例的决策 |
| 选项顺序翻转率 | 打乱选项后，首选答案会不会变 |
| 问题隔离 | 合并问和分开问，结果是否一致 |
| 与老师的 KL | 仅蒸馏场景：学生像不像老师 |

两个核心指标的定义：

**Brier 分数**：

$$
\mathcal{L}_{\text{Brier}}(\mathbf{p}, \mathbf{o}) = \sum_{k}\left(p_k - o_k\right)^2
$$

其中 $\mathbf{p}$ 是预测分布，$\mathbf{o}$ 是真实结果的 one-hot 向量。

**ECE（期望校准误差）**：

$$
\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}\,\left|\operatorname{acc}(b) - \operatorname{conf}(b)\right|
$$

把预测按置信度分成若干桶 $b$：$n_b$ 是桶里的样本数，$N$ 是总样本数，$\operatorname{acc}(b)$ 是桶内准确率，$\operatorname{conf}(b)$ 是桶内平均置信度。

"自动化率"可能是最贴近业务的一个。直观的理解是：按置信度从高到低放行决策，直到错误率触及预算（Kev 的报告口径是 5%），看能放行多少。它直接回答了"这个模型能替我干多少活"。

Kev 的评测工具把这些都打包好了，并且可以对任何一个 System One 端点运行，Jev 也包括在内。它的报告除了准确率、Brier、校准误差，还有选项顺序的变化、问题隔离，以及模型在"不可知"记录上仍然给出高置信度的比例。

### 可复现评测的六条纪律

jev-cookbook 第六章总结的六条规则，值得照抄进任何一份评测报告：

1. **冻结输入。** 锁定题集、选项、模型与 SDK 版本、指标代码，保存文件哈希。
2. **禁止静默兜底。** 固定提示词、重试与预算规则；服务报错就记报错，绝不悄悄换模型重试。
3. **自带参照基线。** 同时报告标签分布、常量预测、随机猜测的表现；小样本附上区间或多次重复。
4. **失败与费用全入账。** 解析失败、HTTP 错误一律记录；只要计费，就计入总成本。
5. **延迟拆口径。** 分开记录冷启动、预热后、端到端的延迟，报 p50 和 p95。
6. **切分调参与测试。** 模型选择、阈值和温度拟合都在校验集上完成，测试集只做最终的一次性报告。

他们还记录了一个真实的教训：2026 年 9 月的一次五模型快照里，没有任何一个模型跑满全部题目，有效覆盖率在 28% 到 60% 之间。只看"成功回答的那些题"的准确率，会得到 100% 这样的假象——**先看覆盖率，再看准确率。**（对照：Sieve 报告 140,178 个请求全答完，覆盖率本身也是竞争力。）

## 常见坑

- **从基座直接微调，而不是从一个现成的决策模型出发。** Kev 用户的那个 0.33 对 0.84，就是这么来的。
- **在测试集上拟合温度。** Lev 和 jev-cookbook 都把它列为红线。在测试集上调出来的校准看起来漂亮，但毫无意义。
- **微调伤及通用能力。** Kev 的文档提到，微调后日期计算曾明显变差，需要专门补数据才恢复；JEV-9B 用"冻结骨干 + System 2 块不训练"来保住 HumanEval。
- **单一温度有局限。** 温度缩放不能重排置信度，所以"错误预算下的自动化率"提升有限；Nimble 拟合全局温度后，64 道 rating 题的 ECE 反而从 0.105 升到 0.177。
- **合成数据可能是负收益。** Jebadiah 的 14,714 题自建合成池让 9B 变差；评分类任务（HelpSteer2）靠人类标签才从 −21.4 救回到 11.9。开源 teacher 标签比 frontier 模型低 12–13 个点。
- **权重平均会收缩 logits。** RSI-Jev 和 FlexDM 都实测到：平均后欠自信，必须重拟合温度。
- **LoRA 强度不是越大越好。** FlexDM：10K 题试训 s=1 时 +0.42，90K 题全量 s=1 时 −0.66，降回 0.5 后 +1.29。
- **数据污染会制造系统性偏置。** FlexDM 的"否"偏置事故：spam/harmlessness 源的否定答案让钓鱼判定相对 −15.2，清洗后 +5.0。
- **起点用 chat 版而不是 base 版。** Lev（chat prompt 风格值 5.7 分）和 Jebadiah（+2.15）都验证过；base 版 Noul 直接崩到正类基率。
- **问题隔离不等于选项顺序无关。** 同一个问题内部的选项顺序仍然会影响答案，评测里要有这一项。
- **数据太少。** 几百条样本的微调，增益可能就在噪声里（Kev：400 条时增益落在噪声内）。

## 延伸阅读

- [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index)——社区榜单，含[方法论](https://huggingface.co/spaces/multimodalart/jev-decision-index/blob/main/methodology.html)、[评测仓库](https://github.com/apolinario/decision-index)与全部原始数据
- 本站「训练路线」四个子章节——监督微调、校准项与混合目标、蒸馏、RLCD 与强化学习，17 个模型各一页
- [Kev](https://github.com/jaredpalmer/kev)——训练、微调、评测、部署的完整流程；[模型卡](https://github.com/jaredpalmer/kev/tree/main/docs/model-cards)列出了每个阶段的训练数据与成本
- [How we trained Clef](https://blog.cloudflare.com/clef-decision-models)——Cloudflare 公开的训练方法
- [Lev 的训练文档](https://github.com/InterfazeAI/lev/blob/main/docs/TRAINING.md)——关于校准集与分桶温度拟合的详细讨论
- [GLiDE 论文](https://arxiv.org/html/2611.26509v1)——蒸馏目标分布构造与消融写得最细的一篇
- [Laya](https://github.com/NandhaKishorM/laya)、[JevEmbed](https://github.com/HITsz-TMG/JevEmbed)、[Nimble](https://github.com/bespokelabsai/nimble)——三种不同取向的开源实现
- [jev-cookbook](https://github.com/datawhalechina/jev-cookbook) 第六章（评测方法）与第十章（本地模型微调，含中文数据集构造）
- 上一篇：[推断的架构：Jev 内部长什么样](../jev-internals.md)；回看：[Jev 是怎么训练出来的](../training-pipeline.md)
