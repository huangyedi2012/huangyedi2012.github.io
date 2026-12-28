---
slug: /open-source/omnijev
sidebar_position: 4
title: OmniJev：FiLM 头 + 序数头的多模态决策模型
description: 北京中关村学院/CASIA/智进化的 OmniJev：Qwen3.5-{0.8,2,4}B + LoRA r32 + FiLM 决策头与 CORAL/CORN 序数头，前缀分支缓存隔离线性注意力泄漏，Jev 兼容 system_one 接口（abstain 与 region 扩展）；Apache-2.0
keywords: [OmniJev, 中关村学院, CASIA, FiLM, CORAL, 序数回归, Gated DeltaNet, 分支缓存, abstain, region, 视频 mosaic, System One, ms-swift]
---

# OmniJev：FiLM 头 + 序数头的多模态决策模型

> **开发方 · 北京中关村学院 / 中国科学院自动化研究所 / 智进化**（项目主页 [omnijev.net](https://omnijev.net/)，GitHub `tinnel123666888/OmniJev`，论文暂未发布）；代码与 adapter 权重 **Apache-2.0**。

**OmniJev** 是一个把"操作/界面/游戏决策"塞进 Jev 式打分接口的多模态小模型家族：`Qwen3.5-{0.8B, 2B, 4B}` + LoRA r32，一次请求读 ≤4 张有序图片或一段视频（离线转 16 帧 4×4 mosaic），`choice` / `noul` / `score` 之外还自带 **abstain 列与 region（框选）** 两个扩展。训练细节披露有限，但工程与校准的坑都写得诚实。

| 项目 | 内容 |
| --- | --- |
| 基座 | `Qwen3.5-{0.8B, 2B, 4B}`（4B 为 hybrid：Gated DeltaNet + 视觉塔）+ LoRA r32 adapter |
| 头 | `head.pt`（FiLM 双 MLP 打分头）+ `ord.pt`（CORAL/CORN 序数回归头）+ `new_tok_emb.pt`（两个新 token `<\|opt\|>` / `<\|/opt\|>`）+ `head_meta.json` |
| 损失 | 官方只写"概率评分规则"，未给公式（ms-swift 实现为 `ce_rps`：无标签平滑 CE + score 题未归一化 RPS） |
| 数据 | 宣传约 27 万条决策记录 / 130 万类型化问题（v1.1 注明仍在审计）；来源含 AndroidControl、Mind2Web、LIBERO-10、Charades-STA、Atari/棋类、HaGRID 手势、音频频谱图等；**数据集未公开下载** |
| 校准 | 独立校准集（dev 7,767 / test 17,754 题）按题型温度缩放（LBFGS）+ noul 偏置；4B choice ECE 2.20%→1.44% |
| 榜单 | **未上榜** Jev Decision Index（榜上的 "Jev-Omni" 是另一个模型，见下） |
| 接口 | Python 层 Jev 兼容 `system_one(state, questions)`（镜像 `/v1/systemone`）；无 HTTP server，在线 demo 在官网 |
| 许可 | Apache-2.0 |

## 1. 模型结构

![OmniJev 架构：state、最多 4 张有序图（或一段视频离线转成 16 帧 4×4 mosaic）与问题拼成 prompt，选项包裹在新增的 opt 标记对里；Qwen3.5-4B hybrid 加载 LoRA r32，用前缀分支缓存隔离各选项——共享前缀只前向一次，每个（问题,选项）对经 expand_cache 复用缓存，避免线性注意力递归状态泄漏；隐状态经 FiLM 双 MLP 决策头与 CORAL/CORN 序数头打分，choice 含 abstain 列；题内 softmax 后按题型温度与 noul 偏置校准输出](/img/omnijev-architecture.svg)

*图：依据官方 GitHub `mso/infer.py`、`mso/branch.py` 与 README 绘制。*

### 头部：三件套而不是一个矩阵

- **FiLM 双 MLP 打分头（`head.pt`）**：选项包裹在两个新增 token `<|opt|>` / `<|/opt|>` 里，头在这些位置的隐状态上打分；FiLM（特征级线性调制）让问题表示控制选项特征的缩放与偏移。
- **CORAL/CORN 序数回归头（`ord.pt`）**：`score` 题不用普通 softmax，而是把有序档位拆成一组二元"是否 ≥ 第 k 档"的累积判断——序数一致性由结构保证，这与本站[校准路线](../calibrated/overview.md)里 Lev 的 ordinal 项是同一思想的更早落地。
- **新 token embedding（`new_tok_emb.pt`）**：两个新 token 的嵌入随头一起训练；`choice` 的选项集额外多一列 **abstain**（弃权），`region` 选项可带 0–1000 坐标的框。

### 前缀分支缓存：线性注意力的泄漏对策

Gated DeltaNet 的递归状态沿序列携带，block-diagonal 掩码隔离不了"选项之间"的互相污染。OmniJev 的做法与 ms-swift 后来给它的实现一致：**共享前缀（chat 模板 + 图 token + 指令）只前向一次**，保留 KV/递归缓存；每个（问题， 选项）对是一行，经 `expand_cache` 复用前缀缓存、物理隔离。代价是该分支与 `gradient_checkpointing` 互斥（HF 会强制关 cache），省显存要用分支内 checkpoint（ms-swift 里即 `MSO_BRANCH_CKPT`）。

## 2. 损失函数

**官方只写"损失采用概率评分规则"，未给公式。** 两个可核对的锚点：

- ms-swift 的接入把默认损失实现为 `ce_rps`——**无标签平滑的 masked soft CE + 仅 `score` 题的未归一化 RPS**；框架注释明确说"标签平滑不是 proper scoring rule，会偏移概率"，与官方表述一致；
- `score` 题另走 CORAL/CORN 序数头，其训练目标是累积二元判断的 CE之和：

$$
\mathcal{L}_{\text{ord}} = \sum_{k=1}^{L-1} \mathbb{1}[y \ge k]\,\log \sigma(g_k) + \mathbb{1}[y < k]\,\log(1-\sigma(g_k))
$$

（$g_k$ 为第 $k$ 个累积判断的 logit；完整损失官方未公布，此为标准 CORAL 形式，本站补注。）

训练方式：LoRA r32 + 头联合训练；v1.1 三尺寸分别续训 5,000 / 4,000 / 3,000 步；另有 0.8B 的生成式 SFT 对照（12,500 步，lr 1e-4）。数据来源覆盖 AndroidControl、Mind2Web（官方切分）、LIBERO-10、Charades-STA 视频构造的 events 题、Atari/贪吃蛇/五子棋/象棋、HaGRID 手势、音频频谱图等；**POPE 与 LongVideoBench 未进入训练**（榜上成绩因此可作为泛化参考）。

### 校准

独立校准集（dev 7,767 题 + test 17,754 题）上按题型做温度缩放（LBFGS 拟合 per-kind 温度），4B 额外有 noul 偏置 0.0531。官方口径的效果：4B choice ECE 2.20%→1.44%，noul 2.35%→1.00%，score 5.24%→3.42%。

## 3. 工程优化

- **视频**：不支持原始视频输入——`video_state()` 用 ffmpeg/ffprobe 均匀采样 16 帧带时间戳、拼成 4×4 mosaic 当单图（官方在线页同样如此）。
- **延迟**：官网 4B 单图单题服务端中位 **103 ms**（A100、768-token 图预算）；同图 12 题 153 ms；整段视频约 1 s；0 生成 token。
- **微调插件**：ms-swift 已接入（`--model_type omnijev`，`ce_rps`；需 `OMNIJEV_HEAD/ORD/HEAD_META/NEW_TOK_EMB` 指向 adapter 目录的四件套，`MSO_BRANCH_CKPT=1` 省显存）——见[统一微调工具](../overview.md#统一微调工具ms-swift-的-decision-任务)。

## 评测（官方自报）

- **30 任务族汇总（v1.1）**：OmniJev-4B 家族等权准确率 **70.00%** / 按题加权 70.82% / 家族平均 ECE 5.89%（基模 Qwen3.5-4B 仅 40.12%）；0.8B 64.52%、2B 64.46%。逐族如 androidcontrol 77.30、web 76.80、safety 99.53、robot_long 85.04、POPE 84.73、LongVideoBench 56.80（未训练域，官方如实保留回退）。
- **官网 held-out**：LIBERO-10 80.7、Mind2Web test 73.3、Charades-STA 85.9、Catch game 87.0、HaGRID+safety 98.7、OK-VQA（候选池）80.9。
- **诚实更正记录**：A-OKVQA genmcq 因标签错误撤回；Mario 56.05% 混入是非题（纯下一动作仅 43.52%）；演示为离线回放、未证明闭环控制——这些更正写在 README 里，可信度信号不错。
- **榜单**：**未上榜**。注意三个撞名实体：榜上的 "Jev-Omni"（akhilaaa3，Gemma-4-12B）与 HF org "OmniJev"（实为 OneJev 系项目）都**不是**本页的 OmniJev（tinnel123 / 中关村学院，Qwen3.5 底座）。

## 部署

```bash
# Python API（Jev 兼容契约，无 HTTP server）
from mso.infer import MSO1
model = MSO1(ckpt, base)
model.system_one(state, questions)   # mirrors POST /v1/systemone + abstain/region 扩展
```

- 权重：Hugging Face [`tinnel123/OmniJev`](https://huggingface.co/tinnel123/OmniJev) / ModelScope [`AI-ModelScope/OmniJev`](https://modelscope.cn/models/AI-ModelScope/OmniJev)（官方镜像，逐字同版）；在线 demo：[omnijev.net/try.html](https://omnijev.net/try.html)。
- 微调：ms-swift `--model_type omnijev`。

## 小结

OmniJev 是"小模型 + 复杂决策"的路线样本：0.8B–4B 的 Qwen3.5 底座配 LoRA r32，用 FiLM 头 + CORAL/CORN 序数头把 choice/score 的结构先验写进网络，再以前缀分支缓存绕开线性注意力泄漏，接口在 Jev 契约上加了 abstain 与 region 两个务实扩展。它证明 4B 级模型也能在操作/界面类任务上到 70% 家族均分，但代价是披露有限——损失只有一句"概率评分规则"、数据集不公开、也没有独立榜单成绩；三个同名实体（OmniJev / Jev-Omni / OneJev）的混淆风险也值得选型时留心。工程上最值得借鉴的是分支缓存与序数头这两个可以直接搬走的组件。

## 原文

- 仓库：[tinnel123666888/OmniJev](https://github.com/tinnel123666888/OmniJev)（`mso/infer.py` 的 system_one 契约、`mso/branch.py` 分支缓存、`docs/results_v11_zh.md` 逐族成绩）
- 项目主页与在线 demo：[omnijev.net](https://omnijev.net/) · [try.html](https://omnijev.net/try.html)
- 权重：[tinnel123/OmniJev](https://huggingface.co/tinnel123/OmniJev) · [ModelScope 镜像](https://modelscope.cn/models/AI-ModelScope/OmniJev)
- 微调插件：ms-swift [`--model_type omnijev`](https://github.com/modelscope/ms-swift/blob/main/docs/v4/source/BestPractices/Decision.md)（`ce_rps`）
