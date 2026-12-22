---
sidebar_position: 2
title: 模型选型
description: 有哪些好用的 Jev 模型？官方 Jev 的三个版本，以及 Clef、Kev、Lev、Laya、OpenJev 等开源替代方案的对比、部署方法与选型建议
keywords: [Jev 模型, Jev 开源替代, Clef, Kev, Lev, Laya, OpenJev, JEV-9B, 决策模型, System One 模型]
---

# 模型选型

:::note[信息时效]
本页信息截至 **2026 年 12 月 19 日**。这个领域几乎是按周迭代的，新版本和新模型请以各自的仓库为准。
:::

Jev 发布三个月，"System One 模型"已经从一家公司的产品变成了一个品类。选型之前先分清三类东西：

| 类别 | 说明 | 代表 |
| --- | --- | --- |
| 官方 Jev | 闭源，只能通过托管 API 使用 | `jev-1.16.0`、`jev-1.14.0`、`jev-1.13.0` |
| Jev 接口兼容的开源模型 | 权重开放，可以本地部署；实现了同一套 `/v1/systemone` 接口 | Clef、Kev、Lev、Laya、OpenJev |
| 同类的其他模型与工具 | 思路相同但接口不同，或者本身是工具包 | JEV-9B、Nimble、JevEmbed、NanoJev |

## 官方 Jev

| | Jev 1.16 | Jev 1.14 | Jev 1.13 |
| --- | --- | --- | --- |
| 模型 ID | `jev-1.16.0` | `jev-1.14.0` | `jev-1.13.0` |
| 发布日期 | 2026-12-16 | 2026-10-14 | 2026-09-15 |
| 长期支持 | LTSafe，保证 24 个月 | — | — |
| 价格（每百万输入 token） | \$0.042（2026 年底前 \$0.021） | \$0.042 | \$0.042 |
| 上下文 | 每次请求 64k / 每个问题 32k | 同左 | 同左 |
| 输入 | 文本、图片 | 文本、图片 | 文本、图片 |
| 问题类型 | Choice、Score、Noul、Box | 同左 | Choice、Score、Noul |

几个使用上的要点（均来自[官方文档](https://docs.typesafe.ai/models)）：

- **输出 token 免费**，只按输入 token 计费。
- **`jev-latest` 目前指向 1.14.0**，是最新稳定版，也是 SDK 的默认值；`jev-preview` 指向 1.16.0。别名会移动，生产环境请直接写版本号。
- **1.16 是第一个 LTSafe 模型**：保证可用到至少 2028 年 12 月 16 日，退役前至少提前 12 个月通知。1.14 和 1.13 暂不下线。
- **长上下文要显式开启**：请求带上 `TypeSafe-Danger-Zone-Long-Context: true`，两个上限都提到 262k，单价不变。三个版本都支持，但请求越长越慢，准确率也可能下降。
- **有仅在美国处理的端点** `api.us.typesafe.ai`，价格是标准价的 1.1 倍。
- **不提供微调**。所有账户共用同一套权重，TypeSafe 声明不会用客户的请求或响应来训练。

适合谁：想最快用上、不想管运维、对质量稳定性要求高、没有私有化部署的硬性要求。

## 开源替代：接口兼容的五款

这些模型都实现了 Jev 的请求与响应格式，多数可以直接把 TypeSafe SDK 的 `base_url` 指过去。

<div className="table-scroll">

| 模型 | 出品方 | 基座 | 规模 | 许可证 | 定位 |
| --- | --- | --- | --- | --- | --- |
| Clef / Clef-flash | Cloudflare | Qwen3.8-27B / Qwen3.5-9B | 27B / 9B | Apache-2.0 | 大厂出品，支持图片，64k 上下文 |
| Kev | Jared Palmer | Qwen3.5、Qwen3.8 | 0.8B / 4B / 9B / 27B | Apache-2.0 | 最适合自己训练和微调，训练代码全开 |
| Lev | Interfaze AI | Qwen3.5-4B | 4B | Apache-2.0 | 轻量，校准做得细致 |
| Laya | Convai Innovations | ModernBERT-large | 421M | Apache-2.0 | 极小的编码器方案，延迟最低 |
| OpenJev | OpenJev 项目 | Qwen 系 | 27B | 权重 CC BY-NC 4.0（非商用） | 接口兼容，但权重限制商用 |

</div>

### Kev

[Kev](https://github.com/jaredpalmer/kev) 是一组"可以自己训练、自己运行"的小型决策模型，目前以 Kev 1.0 发布，四个尺寸一起版本化。架构是 Qwen 基座加一个 rank-16 的 LoRA 适配器和一个小的 pointer head；27B 版是全量微调，以完整权重发布。

```bash
git clone https://github.com/jaredpalmer/kev.git && cd kev
uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

:::warning[别装错包]
`pip install kev` 装的是另一个毫不相关的包（一个 2016 年的 ORM）。Kev 没有发布到 PyPI，按上面的方式从源码安装。
:::

官方的建议是**从 Kev-4B 开始**：显卡更大就上 9B，有 80 GB 显存且要最准的 Kev 就上 27B，体积比准确率重要时用 0.8B。0.8B 可以在任意 4 GB 显卡或任意 Apple Silicon Mac 上跑；4B 需要 32 GB 的 Mac。支持 CUDA 和 Apple Silicon（通过 MLX）。不想装东西可以先在 [Hugging Face Space](https://huggingface.co/spaces/jaredpalmer/kev) 里试。

Kev 的价值不只在那几个模型：它的训练代码（`kev.train`）、冻结的评测集、校准脚本和微调流程全部开源，是研究"Jev 式模型怎么造"的一个很好的起点。详见[开源复现综述](../02-training/open-source/overview.md)。

### Clef / Clef-flash

[Clef](https://blog.cloudflare.com/clef-decision-models) 是 Cloudflare 在 2026 年 10 月 1 日开源的决策模型，大模型 Clef 基于 Qwen3.8-27B，Clef-flash 基于 Qwen3.5-9B，均为 Apache-2.0。权重在 Hugging Face 上（[`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef)、[`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash))，也托管在 Workers AI 上。

三个和 Jev 不同的地方：

- **有视觉编码器**，可以直接对图片分类（Clef 发布时 Jev 还只支持文本）。
- **上下文更长**：Cloudflare 称 Clef 是 64k，对比 Jev 每个问题 32k 的上限。
- Cloudflare 称它与 Jev **完全接口兼容**，换过去只需改端点、密钥和模型名。

Clef 偏重精度，Clef-flash 偏重延迟。Cloudflare 同时推出了针对 Clef 的强化学习微调服务：先由工程师团队手工协助，之后会开放自助平台。

### Lev

[Lev](https://huggingface.co/interfaze-ai/lev) 是 Interfaze AI 的 4B 模型：Qwen3.5-4B 上加一个 rank-32 的 LoRA 适配器，明确声明与 TypeSafe AI 没有关联。模型卡给出的安装与启动方式：

```bash
pip install "lev[serve] @ git+https://github.com/Abhinavexists/lev#subdirectory=packages/lev"

lev serve --checkpoint interfaze-ai/lev --host 0.0.0.0 --port 8000
```

Lev 的[训练文档](https://github.com/InterfazeAI/lev/blob/main/docs/TRAINING.md)把"校准"这件事讲得特别透彻。它专门用一个与训练集、测试集都不相交的校准集来拟合温度，并且是按"问题类型 × 读出模式 × 选项数区间"分桶拟合的，因为几种问题产生的分布形状不一样，一个全局的标量照顾不过来。

### Laya

[Laya](https://huggingface.co/convaiinnovations/laya) 走的是另一条路线：不用生成式的解码器，而是用双向编码器 ModernBERT-large 加一个决策头，总共 421M 参数。另有一个基于 mmBERT-base 的多语言版本，322M 参数。

```bash
pip install "laya[serve]"
LAYA_DEVICE=cuda LAYA_PRELOAD=1 laya-serve   # 监听 0.0.0.0:8000
```

它的本地服务暴露与 Jev 相同的 `POST /v1/systemone` 请求和响应结构，现有的 TypeSafe 客户端改一下 `base_url` 就能用。作者自测的 p50 延迟是 32.8 毫秒。Laya 的训练代码是开源的，其中包括一个 RLCD 风格的训练目标，适合研究训练方法。

### OpenJev

[OpenJev](https://huggingface.co/openjev/openjev) 是一个 27B 的模型，请求和响应格式跟随托管的 Jev API，为 Jev 写的客户端可以指向自己的服务器。要注意许可证：**权重是 CC BY-NC 4.0，不能商用**（商用授权需联系作者），服务代码是 Apache-2.0。

启动分两步，先用 vLLM 起模型，再在前面挂一层决策 API：

```bash
pip install "vllm==0.29.0" "openai==3.16.2" "httpx==0.28.1"
hf download openjev/openjev --local-dir openjev

# 1. 模型
vllm serve ./openjev --host 127.0.0.1 --served-model-name qwen --port 8000 \
  --enable-prefix-caching --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image":1}' --trust-remote-code --max-num-seqs 256 \
  --max-logprobs 64 --gdn-prefill-backend triton --quantization fp8

# 2. 前面的决策 API
VLLM=http://localhost:8000/v1 TOKENIZER=./openjev \
READOUT_T=0.85 READOUT_NOUL_T=1.829074 READOUT_NOUL_BIAS=0 \
READOUT_TARGETED=1 READOUT_INSTR_STYLE=pyrepr SHIM_STAGGER=1 \
python openjev/helper/shim.py --host 127.0.0.1 --port 3000
```

之后向 `http://localhost:3000/v1/systemone` 发请求即可。

## 接口不兼容，但值得知道的

### JEV-9B：从 Jev 蒸馏

[JEV-9B](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B) 是 AutoTrust 的作品。它的思路最直接：**拿 Jev 1.13 的输出分布当老师**。基座是冻结的 Qwen3.5-9B，只训练了一个 LoRA 适配器和一个 24 槽的决策头，共 40.2M 参数，占基座的 0.5%，在一张 B200 上训练约 3 小时。

结果：与 Jev 输出分布的 KL 散度约 0.019（0 表示完全相同），Choice 首选答案的一致率 90.2%，在带人工金标的 16 选项基准上达到老师的 90%（0.694 对 0.769）。

限制也很明显：只支持 2–16 个选项的 Choice 和 0–5 的 Score；通过 vLLM 的提示模板提供服务，不是 Jev 的 API 形状。

### Nimble：对比数据

[Nimble](https://github.com/bespokelabsai/nimble) 是 Bespoke Labs 的模型，Qwen3.5-9B 加 rank-16 LoRA。它的特色在数据：只有 2,676 条"找不同"式的对比对——两条样例几乎一样，只有一个相关事实不同，而这个不同正好翻转正确答案。作者声明没有从 Jev 蒸馏。在 324 题的留出集上，Nimble-9B 是 90.12%，Jev 1.13.0 是 93.21%。

### JevEmbed：一条龙工具包

[JevEmbed](https://github.com/HITsz-TMG/JevEmbed)（哈工大深圳）不是一个模型，而是"把嵌入模型变成决策模型"的工具包，Apache-2.0：数据合成、LoRA 微调、推理服务（同样走 `/v1/systemone`）、基准评测。在它自己的测试集上，Qwen3-Embedding-4B 微调后从 36.29% 提到 85.86%。

### NanoJev：教学级

[NanoJev](https://github.com/TianyuCodings/NanoJev) 是 Qwen3-0.6B 加一个决策头，一共 0.6B，配了四款小游戏演示。它有自己的 `/api/evaluate` 接口，不兼容 Jev API，适合用来理解这类模型的原理。

## 评测数字怎么看

先看一张**同一个测试框架**跑出来的表。这是 Cloudflare 在发布 Clef 时公布的（Jev Decision Index 的部分基准）：

<div className="table-scroll">

| 基准 | Clef | Clef-flash | Jev | DiffusionGemma Jev | Kev 9B | Laya |
| --- | --- | --- | --- | --- | --- | --- |
| BANKING77（macro-F1） | 94.20 | 90.93 | 79.74 | 74.28 | 84.83 | 14.29 |
| When2Call（准确率） | 72.37 | 65.58 | 80.97 | 75.44 | 49.62 | 11.94 |
| BFCL（case exact） | 98.47 | 98.76 | 95.75 | 96.52 | 94.51 | 38.13 |
| ToolRet（nDCG@10） | 69.19 | 66.43 | 65.28 | 61.21 | 64.26 | 12.69 |
| API-Bank（准确率） | 91.93 | 93.11 | 88.19 | 83.66 | 56.30 | 11.41 |
| 中位延迟（毫秒） | 209.3 | 38.8 | 524.1 | 84.4 | 51.4 | 5.8 |

</div>

DiffusionGemma Jev 是 Cloudflare 更早的一个实验，把 DiffusionGemma 改造成输出决策概率。

读这张表要带着四个保留：

1. **它是 Cloudflare 自己跑的**，Jev 用的是哪个版本没有注明。
2. **延迟不可直接比。** Jev 是托管 API 的往返时间，其他是各家自己的硬件和环境。
3. **不同来源的数字不要横向拼。** 同一个 Laya 在 BANKING77 上，自己的模型卡写 0.425，这张表里是 14.29——版本、标签数、测试框架都不同。
4. **各家引用的"Jev Decision Index"是社区榜单**，排名会变，而且各项目自报的分数口径不一。

各家自己公布的、比较干净的几个数字：

| 来源 | 口径 | 开源模型 | Jev |
| --- | --- | --- | --- |
| Kev | 未训练过的新数据集上的准确率 | Kev-27B 0.851 | 0.857 |
| Kev | 同上，MMLU-Pro（知识题） | Kev-27B 0.675 | 0.840 |
| Kev | 5% 错误预算下可自动化的决策比例 | 0.8B–27B：0.14–0.69 | 0.70 |
| Lev | S1Bench 13 个子集的宏平均 | 0.743 | 0.761 |
| OpenJev | 10,000 道文本决策题 | 84.0% | 85.4% |
| Nimble | 324 题留出集 | 90.12% | 93.21% |

一个规律浮现出来：**分类、路由这类"判断形"的任务上，好的开源模型已经离 Jev 不远；差距主要在知识题（取决于基座模型的知识量）和校准的细腻程度。** Kev 的作者说得很坦诚：在 5% 错误预算下能自动化的比例，Kev 是 0.52–0.69，Jev 是 0.70——差距不大，但确实还在。

## 怎么选

| 你的情况 | 建议 |
| --- | --- |
| 想最快用上，不想管运维 | 官方 Jev。生产环境钉住 `jev-1.16.0`（LTSafe）或 `jev-1.14.0` |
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
- 测**长文档**和"不可知"问题上的过度自信。
- 算**总成本**：GPU、运维、延迟，而不只是每次调用的价格。

Kev 的评测工具可以对任何一个 System One 端点跑它的冻结评测集（文档注明 Jev 也包括在内），拿来横向对比很方便。下面是它文档里对本地端点运行的示例：

```bash
uv run python -m kev.benchmark --remote http://127.0.0.1:8009 --suite evals/v4/transfer-v4 --out runs/my-remote   # any System One endpoint, Jev included
```
:::

## 延伸阅读

- 官方：[Models](https://docs.typesafe.ai/models)、[Model changelog](https://docs.typesafe.ai/changelog)
- [Introducing Clef](https://blog.cloudflare.com/clef-decision-models)——Cloudflare 的发布文章，训练方法写得最完整
- [Kev](https://github.com/jaredpalmer/kev)、[Lev](https://huggingface.co/interfaze-ai/lev)、[Laya](https://huggingface.co/convaiinnovations/laya)、[OpenJev](https://huggingface.co/openjev/openjev)、[JEV-9B](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B)、[Nimble](https://github.com/bespokelabsai/nimble)、[JevEmbed](https://github.com/HITsz-TMG/JevEmbed)
- 中文教程与独立评测：[datawhalechina/jev-cookbook](https://github.com/datawhalechina/jev-cookbook)
- 下一站：[三种原语](./primitives.md)，了解 Choice / Score / Noul 到底怎么问。
