# Huangyedi Blogs

基于 [Docusaurus](https://docusaurus.io) 的个人博客，部署于 GitHub Pages：https://huangyedi2012.github.io

## 站点结构

采用**单站多实例文档（multi-instance docs）**组织方式，一个仓库承载所有主题：

```
.
├── docs-llm-basics/           # 主题一：LLM 基础 → /llm-basics（Transformer、Scaling Law…）
├── docs-models/               # 主题二：基座模型 → /models（Gemma 4、Qwen3.8 架构解读）
├── docs-llm-training/         # 主题三：LLM 训练 → /llm-training（预训练、梯度与优化器、分布式训练、微调与对齐、训练框架、损失函数）
├── docs-llm-inference/        # 主题四：LLM 推理 → /llm-inference（解码策略、KV Cache…）
├── docs-agents/               # 主题五：Agent 开发 → /agents（工具调用、MCP…）
├── docs-jev/                  # 主题六：Jev 模型 → /jev（Jev 是什么、用法、RLCD 训练原理与开源复现）
├── src/pages/index.js         # 首页 = 主题导航页（卡片）
├── docusaurus.config.js       # 站点配置（导航栏"主题"下拉菜单 + 重定向）
└── .github/workflows/deploy.yml  # 推送到 main 自动构建部署
```

## 如何新增一个主题（如 `foo`）

1. 新建目录 `docs-foo/`，放入文章（侧边栏按目录自动生成）
2. 新建 `sidebars-foo.js`（可复制 `sidebars-jev.js`，改个 key 名）
3. 在 `docusaurus.config.js` 的 `plugins` 中复制一个 docs 实例：
   `id: 'foo'`, `path: 'docs-foo'`, `routeBasePath: 'foo'`, `sidebarPath: './sidebars-foo.js'`
4. 在 `src/data/topics.js` 的 `TOPICS` 数组中加一条（含 id/label/emoji/description/tags），
   放在期望的位置——数组顺序即导航栏「主题」下拉、页脚、首页卡片的展示顺序，三处自动同步

导航栏只有一个「主题」下拉菜单，主题再多也不会挤。

## 本地开发

```bash
npm install
npm start        # http://localhost:3000，热更新
npm run build    # 产物在 ./build
npm run serve    # 本地预览构建产物
```

## 部署（GitHub Pages）

1. 在 GitHub 创建仓库 **`huangyedi2012.github.io`**（必须这个名字，作为用户主站）
2. 添加远程并首次推送：

   ```bash
   git remote add origin git@github.com:huangyedi2012/huangyedi2012.github.io.git
   git push -u origin main
   ```

3. 仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**
4. 日常写作后，提交并推送到 `main`，GitHub Actions 会自动构建发布（约 1-2 分钟后生效）：

   ```bash
   git add -A
   git commit -m "新增 agent 文章"
   git push
   ```

> 注意：`url` 为 `https://huangyedi2012.github.io`、`baseUrl` 为 `/`（用户主站直接部署在根路径），已在 `docusaurus.config.js` 中配置好。
> `npm run deploy:build` 保留的是 Docusaurus 原生的 gh-pages 部署命令，与本站 Actions 工作流二选一，不要混用。
