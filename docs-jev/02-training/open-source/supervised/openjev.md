---
slug: /open-source/openjev
sidebar_position: 6
title: OpenJev
description: Loop 团队在 Jev 发布 5 天后训出的 OpenJev：Qwen3.8-27B LoRA 微调，会读截图，1 万题公开分类基准 84.1%（Jev 85.3%）；权重 CC BY-NC 4.0
keywords: [OpenJev, Loop, 五天训练, Qwen3.8-27B, 截图, 视觉决策, CC BY-NC]
---

# OpenJev

> **开发方 · Loop**：tryloop.ai，为餐厅行业构建 "agentic coworker"（AI 同事）的公司；OpenJev 是其在 Jev 发布 5 天后的开源复刻，也是最先跑进自家产品的。

Loop 团队（blog.tryloop.ai，为餐厅构建 agentic coworker）在 **Jev 发布 5 天后**（2026-09-20）训出的模型；发布后 11 天下载 14,000+ 次，是 20B+ 开源 Jev 模型中最高的。权重 **CC BY-NC 4.0**（非商业；商用需联系作者）。

| 项目 | 内容 |
| --- | --- |
| 基座 | Qwen3.8-27B（LoRA 微调后合并进发布权重） |
| 数据 | 公开 web/desktop agent 步骤数据集（截图 + 页面文本 + 人类动作）+ 公开分类任务；正确答案在选项列表中**随机移动**防位置偏置 |
| 方法 | LoRA 微调，5 天训练 7 个版本取最好（损失/校准细节未披露） |
| 结果 | 10,000 题公开分类基准 **84.0%**（Jev 85.4%）；独立基准最难问题集 101/108 第一 |
| 榜单 | 未上榜（截至 2026-12-12 数据） |

## 与 Jev 的差异：会读截图

Jev 只读文本，OpenJev 同时读截图。未见网站的截图单步操作：OpenJev **87.4%** vs 基座 68.5% vs Jev（仅文本）51.9%。

## 评测

| 测试 | 微调前（基座） | OpenJev |
| --- | --- | --- |
| Desktop actions（2,000 步） | 76.5% | **88.0%** |
| 未见网站（975 步，读截图） | 68.5% | **87.4%** |
| Reasoning（7 组 × 200 题） | 52.4% | **74.7%** |
| 选项打乱后答案改变（越低越好） | 18.5% | **2.3%** |

- 10,000 题公开分类基准（34 个数据集、8 组，其中 6,922 题为无重叠新增）：OpenJev **84.08%**、基座 80.22%、Nimble 76.06%、Jev 85.29%——Jev 最大优势在 science/facts（89.0% vs 82.5%）；
- 独立基准（14 个开源模型）：最难问题集 **101/108** 正确，第二名开源决策模型仅 72；
- 量化：预设定标准掉点 ≤0.5——FP8 84.20% vs 全模型 84.03%，8-bit MLX 完全一致。

## 工程数字

单张 H100 推理 **低于 200 ms**，约 3 美分 / 1,000 次短决策；餐厅收件箱 72 个决策 6.4 秒（并发 4）；校验检查从 frontier chat 模型的 20 秒降到 0.4 秒。

:::note
这篇博客偏结果展示，**损失函数、学习率、校准方法均未披露**，也没有 ECE/Brier 指标——把它当"5 天能走多远"的案例看更合适。
:::

## 部署

权重在 [`openjev/openjev`](https://huggingface.co/openjev/openjev)，请求和响应格式跟随托管的 Jev API，为 Jev 写的客户端可以指向自己的服务器。注意许可证：**权重是 CC BY-NC 4.0，不能商用**（商用授权需联系作者），服务代码是 Apache-2.0。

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

## 原文

- [Building OpenJev in five days](https://blog.tryloop.ai/building-openjev-in-five-days/)
- 权重：HF `openjev/openjev`（16-bit / FP8 / MLX / GGUF）
