// 全站唯一的主题清单：数组顺序即导航栏「主题」下拉、页脚、首页卡片的展示顺序。
// 新增主题时：在 docusaurus.config.js 加 docs 实例 + sidebars，再在这里加一条即可，
// 导航下拉（TopicDropdown）、页脚、首页卡片自动出现，无需逐处同步。
export const TOPICS = [
  {
    id: 'llm-basics',
    label: 'LLM 基础',
    emoji: '🧠',
    description: 'Transformer、注意力机制、Scaling Law 等大语言模型基本原理。',
    tags: ['Transformer', '注意力机制', 'Scaling Law'],
  },
  {
    id: 'models',
    label: '基座模型',
    emoji: '🏛️',
    description:
      '主流大模型的版本演进路径与开源基座架构解读：GPT、Claude、Gemini 各自怎么演进，Gemma、Qwen 内部怎么设计。',
    tags: ['版本演进', 'Gemma 4', 'Qwen3.8'],
  },
  {
    id: 'llm-training',
    label: 'LLM 训练',
    emoji: '🏋️',
    description: '预训练、梯度与优化器、分布式训练、微调与对齐、损失函数等训练技术。',
    tags: ['预训练', '分布式训练', '损失函数'],
  },
  {
    id: 'llm-inference',
    label: 'LLM 推理',
    emoji: '🚀',
    description: '解码策略、KV Cache、量化与推理加速。',
    tags: ['解码策略', 'KV Cache', '量化'],
  },
  {
    id: 'agents',
    label: 'Agent 开发',
    emoji: '🤖',
    description: '工具调用、规划、记忆与多智能体协作。',
    tags: ['ReAct', 'MCP', '多智能体'],
  },
  {
    id: 'jev',
    label: 'Jev 模型',
    emoji: '⚡',
    description: 'Jev（System One 模型）是什么、怎么用、有哪些模型可选，以及 RLCD 训练原理。',
    tags: ['System One', 'Choice / Score / Noul', 'RLCD'],
  },
];
