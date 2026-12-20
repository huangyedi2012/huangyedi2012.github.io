# Huangyedi Blogs

基于 [Docusaurus](https://docusaurus.io) 的个人博客，部署于 GitHub Pages：https://huangyedi2012.github.io

## 站点结构

采用**单站多实例文档（multi-instance docs）**组织方式，一个仓库承载所有主题：

```
.
├── docs-llm-basics/           # 主题一：LLM 基础 → /llm-basics（Transformer、Scaling Law…）
├── docs-models/               # 主题六：基座模型 → /models（Gemma 4、Qwen3.8 架构解读）
├── docs-llm-training/         # 主题二：LLM 训练 → /llm-training（预训练、微调与对齐）
├── docs-llm-inference/        # 主题三：LLM 推理 → /llm-inference（解码策略、KV Cache…）
├── docs-agents/               # 主题四：Agent 开发 → /agents（工具调用、MCP…）
├── docs-jev/                  # 主题五：Jev 模型 → /jev（Jev 是什么、用法与模型选型、RLCD 训练原理）
├── src/pages/index.js         # 首页 = 主题导航页（卡片）
├── docusaurus.config.js       # 站点配置（导航栏"主题"下拉菜单 + 重定向）
└── .github/workflows/deploy.yml  # 推送到 main 自动构建部署
```

## 如何新增一个主题（如 `foo`）

1. 新建目录 `docs-foo/`，放入文章（侧边栏按目录自动生成）
2. 新建 `sidebars-foo.js`（可复制 `sidebars-jev.js`，改个 key 名）
3. 在 `docusaurus.config.js` 的 `plugins` 中复制一个 docs 实例：
   `id: 'foo'`, `path: 'docs-foo'`, `routeBasePath: 'foo'`, `sidebarPath: './sidebars-foo.js'`
4. 在 navbar 的「主题」dropdown 和 footer 中各加一行 `{label: 'Foo', to: '/foo'}`
5. 在 `src/pages/index.js` 的 `TOPICS` 数组中加一张卡片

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
4. 日常写作后，一条命令完成提交与部署：

   ```bash
   npm run deploy                 # 默认提交信息
   npm run deploy -- "新增 agent 文章"   # 自定义提交信息
   ```

   它会 `git add -A` → commit → push 到 main，GitHub Actions 自动构建发布（约 1-2 分钟后生效）。

> 注意：`url` 为 `https://huangyedi2012.github.io`、`baseUrl` 为 `/`（用户主站直接部署在根路径），已在 `docusaurus.config.js` 中配置好。
> `npm run deploy:build` 保留的是 Docusaurus 原生的 gh-pages 部署命令，与本站 Actions 工作流二选一，不要混用。
