# Huangyedi Blogs

基于 [Docusaurus](https://docusaurus.io) 的个人博客，部署于 GitHub Pages：https://huangyedi2012.github.io

## 站点结构

采用**单站多实例文档（multi-instance docs）**组织方式，一个仓库承载所有主题：

```
.
├── docs-llm/                  # 主题一：LLM 原理与实践 → /llm
│   ├── 01-principles/         # 基础原理（Transformer、Scaling Law…）
│   ├── 02-training/           # 训练（预训练、微调与对齐）
│   ├── 03-inference/          # 推理（解码策略、KV Cache…）
│   └── 04-agents/             # Agent
├── docs-jev/                  # 主题二：JEV 模型 → /jev
│   ├── 01-usage/              # 基本用法
│   └── 02-training/           # 训练原理
├── src/pages/index.js         # 首页 = 主题导航页（卡片）
├── docusaurus.config.js       # 站点配置（导航栏"主题"下拉菜单）
└── .github/workflows/deploy.yml  # 推送到 main 自动构建部署
```

## 如何新增一个主题（如 `foo`）

1. 新建目录 `docs-foo/`，放入文章（侧边栏按目录自动生成）
2. 新建 `sidebars-foo.js`（可复制 `sidebars-llm.js`，改个 key 名）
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
2. 推送本仓库：

   ```bash
   git remote add origin git@github.com:huangyedi2012/huangyedi2012.github.io.git
   git push -u origin main
   ```

3. 仓库 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**
4. 之后每次 push 到 `main`，Actions 会自动构建并发布

> 注意：`url` 为 `https://huangyedi2012.github.io`、`baseUrl` 为 `/`（用户主站直接部署在根路径），已在 `docusaurus.config.js` 中配置好。
