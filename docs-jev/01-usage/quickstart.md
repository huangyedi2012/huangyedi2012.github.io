---
sidebar_position: 1
title: 快速上手
description: JEV 模型的安装与基本推理示例
---

# 快速上手

（示例文章，替换为你的正式内容）

## 安装

```bash
pip install jev  # 示例命令，替换为实际的安装方式
```

## 基本推理

```python
from jev import JevModel

model = JevModel.from_pretrained("jev/jev-base")
output = model.generate("你的输入")
print(output)
```

## 常见任务

- [ ] 文本/视觉理解示例
- [ ] 实时交互任务示例
- [ ] 与 LLM（System Two）配合的示例
