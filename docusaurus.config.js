// @ts-check
// `@type` JSDoc annotations allow editor autocompletion and type checking
// (when paired with `@ts-check`).
// There are various equivalent ways to declare your Docusaurus config.
// See: https://docusaurus.io/docs/api/docusaurus-config

import {themes as prismThemes} from 'prism-react-renderer';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// 数学公式支持（LaTeX）：所有 docs 实例共用
const mathPlugins = {
  remarkPlugins: [remarkMath],
  rehypePlugins: [rehypeKatex],
};

// This runs in Node.js - Don't use client-side code here (browser APIs, JSX...)

// 主题列表：新增主题时在这里加一条 docs 实例 + 导航下拉项 + 首页卡片即可
const topics = {
  llmBasics: {
    id: 'llm-basics',
    label: 'LLM 基础',
    description: 'Transformer、注意力机制、Scaling Law 等大语言模型基本原理',
    emoji: '🧠',
  },
  llmTraining: {
    id: 'llm-training',
    label: 'LLM 训练',
    description: '预训练、微调（SFT）与对齐（RLHF / DPO）等训练技术',
    emoji: '🏋️',
  },
  llmInference: {
    id: 'llm-inference',
    label: 'LLM 推理',
    description: '解码策略、KV Cache、量化与推理加速',
    emoji: '🚀',
  },
  agents: {
    id: 'agents',
    label: 'Agent 开发',
    description: '工具调用、规划、记忆与多智能体协作',
    emoji: '🤖',
  },
  models: {
    id: 'models',
    label: '基座模型',
    description: '主流大模型的版本演进路径与 Gemma 4、Qwen3.8 等开源基座的架构解读',
    emoji: '🏛️',
  },
  jev: {
    id: 'jev',
    label: 'Jev 模型',
    description: 'Jev（System One 模型）是什么、怎么用、模型怎么选，以及 RLCD 训练原理',
    emoji: '⚡',
  },
};

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: 'Huangyedi 的博客',
  tagline: 'AI 主题博客：LLM / Jev 及更多',
  favicon: 'img/favicon.ico',

  // Future flags, see https://docusaurus.io/docs/api/docusaurus-config#future
  future: {
    v4: true, // Improve compatibility with the upcoming Docusaurus v4
  },

  // 部署为用户主站 huangyedi2012.github.io，baseUrl 保持 '/'
  url: 'https://huangyedi2012.github.io',
  baseUrl: '/',

  // GitHub pages deployment config.
  organizationName: 'huangyedi2012',
  projectName: 'huangyedi2012.github.io',

  onBrokenLinks: 'throw',

  i18n: {
    defaultLocale: 'zh-Hans',
    locales: ['zh-Hans'],
  },

  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        // 不使用默认 docs / blog 插件，改用下方多实例 docs 插件
        docs: false,
        blog: false,
        theme: {
          customCss: './src/css/custom.css',
        },
      }),
    ],
  ],

  plugins: [
    [
      '@docusaurus/plugin-content-docs',
      /** @type {import('@docusaurus/plugin-content-docs').Options} */
      {
        id: 'llm-basics',
        path: 'docs-llm-basics',
        routeBasePath: 'llm-basics',
        sidebarPath: './sidebars-llm-basics.js',
        ...mathPlugins,

        editUrl: 'https://github.com/huangyedi2012/huangyedi2012.github.io/edit/main/',
      },
    ],
    [
      '@docusaurus/plugin-content-docs',
      /** @type {import('@docusaurus/plugin-content-docs').Options} */
      {
        id: 'llm-training',
        path: 'docs-llm-training',
        routeBasePath: 'llm-training',
        sidebarPath: './sidebars-llm-training.js',
        ...mathPlugins,

        editUrl: 'https://github.com/huangyedi2012/huangyedi2012.github.io/edit/main/',
      },
    ],
    [
      '@docusaurus/plugin-content-docs',
      /** @type {import('@docusaurus/plugin-content-docs').Options} */
      {
        id: 'llm-inference',
        path: 'docs-llm-inference',
        routeBasePath: 'llm-inference',
        sidebarPath: './sidebars-llm-inference.js',
        ...mathPlugins,

        editUrl: 'https://github.com/huangyedi2012/huangyedi2012.github.io/edit/main/',
      },
    ],
    [
      '@docusaurus/plugin-content-docs',
      /** @type {import('@docusaurus/plugin-content-docs').Options} */
      {
        id: 'agents',
        path: 'docs-agents',
        routeBasePath: 'agents',
        sidebarPath: './sidebars-agents.js',
        ...mathPlugins,

        editUrl: 'https://github.com/huangyedi2012/huangyedi2012.github.io/edit/main/',
      },
    ],
    [
      '@docusaurus/plugin-content-docs',
      /** @type {import('@docusaurus/plugin-content-docs').Options} */
      {
        id: 'models',
        path: 'docs-models',
        routeBasePath: 'models',
        sidebarPath: './sidebars-models.js',
        ...mathPlugins,

        editUrl: 'https://github.com/huangyedi2012/huangyedi2012.github.io/edit/main/',
      },
    ],
    [
      '@docusaurus/plugin-content-docs',
      /** @type {import('@docusaurus/plugin-content-docs').Options} */
      {
        id: 'jev',
        path: 'docs-jev',
        routeBasePath: 'jev',
        sidebarPath: './sidebars-jev.js',
        ...mathPlugins,

        editUrl: 'https://github.com/huangyedi2012/huangyedi2012.github.io/edit/main/',
      },
    ],
    // 旧 /llm 路径重定向到新的 /llm-basics
    [
      '@docusaurus/plugin-client-redirects',
      {
        redirects: [
          {from: '/llm', to: '/llm-basics'},
          {from: '/llm/:subpath*', to: '/llm-basics'},
          // 架构推断移回训练原理目录、取消分类导航页后的旧链接兼容
          {from: '/jev/architecture/jev-internals', to: '/jev/training/jev-internals'},
          {from: '/jev/architecture', to: '/jev/training/jev-internals'},
          {from: '/jev/training', to: '/jev/training/training-pipeline'},
          {from: '/jev/training/open-source-practice', to: '/jev/open-source/overview'},
          {from: '/jev/usage', to: '/jev/usage/models'},
          // 基座模型主题重构：演进路径并入总览、按厂商分目录后的旧链接兼容
          {from: '/models/model-lineage', to: '/models/'},
          {from: '/models/model-lineage/openai', to: '/models/openai'},
          {from: '/models/model-lineage/anthropic', to: '/models/anthropic'},
          {from: '/models/model-lineage/google', to: '/models/google'},
          {from: '/models/model-lineage/deepseek', to: '/models/deepseek'},
          {from: '/models/model-lineage/qwen', to: '/models/qwen'},
          {from: '/models/model-lineage/meta-llama', to: '/models/meta'},
          {from: '/models/model-lineage/xai-grok', to: '/models/xai'},
        ],
      },
    ],
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      announcementBar: {
        id: 'relaunch',
        content:
          '🎉 博客全新改版上线：暗色科技风主题，欢迎阅读与反馈',
        backgroundColor: '#1d4ed8',
        textColor: '#ffffff',
        isCloseable: true,
      },
      image: 'img/docusaurus-social-card.jpg',
      colorMode: {
        respectPrefersColorScheme: true,
      },
      navbar: {
        title: 'Huangyedi Blogs',
        logo: {
          alt: 'Site Logo',
          src: 'img/logo.svg',
        },
        items: [
          // 所有主题收进一个下拉菜单。标题动态显示当前主题：
          // src/theme/NavbarItem 会拦截 label 为「主题」的 dropdown，替换为动态组件
          {
            type: 'dropdown',
            label: '主题',
            position: 'left',
            items: [
              {label: topics.llmBasics.label, to: '/llm-basics'},
              {label: topics.llmTraining.label, to: '/llm-training'},
              {label: topics.llmInference.label, to: '/llm-inference'},
              {label: topics.agents.label, to: '/agents'},
              {label: topics.models.label, to: '/models'},
              {label: topics.jev.label, to: '/jev'},
            ],
          },
          {to: '/', label: '首页', position: 'left'},
          {
            href: 'https://github.com/huangyedi2012',
            label: 'GitHub',
            position: 'right',
          },
        ],
      },
      footer: {
        style: 'dark',
        links: [
          {
            title: '主题',
            items: [
              {label: topics.llmBasics.label, to: '/llm-basics'},
              {label: topics.llmTraining.label, to: '/llm-training'},
              {label: topics.llmInference.label, to: '/llm-inference'},
              {label: topics.agents.label, to: '/agents'},
              {label: topics.models.label, to: '/models'},
              {label: topics.jev.label, to: '/jev'},
            ],
          },
          {
            title: '更多',
            items: [
              {
                label: 'GitHub',
                href: 'https://github.com/huangyedi2012',
              },
            ],
          },
        ],
        copyright: `Copyright © ${new Date().getFullYear()} huangyedi2012. Built with Docusaurus.`,
      },
      prism: {
        // 代码块在亮暗模式下都用深色主题，保持科技感一致性
        theme: prismThemes.nightOwl,
        darkTheme: prismThemes.nightOwl,
      },
    }),
};

export default config;
