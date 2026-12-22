import clsx from 'clsx';
import Link from '@docusaurus/Link';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import Layout from '@theme/Layout';
import Heading from '@theme/Heading';
import styles from './index.module.css';

// 主题目录：新增主题时加一条即可自动出现在首页
const TOPICS = [
  {
    id: 'llm-basics',
    emoji: '🧠',
    title: 'LLM 基础',
    description: 'Transformer、注意力机制、Scaling Law 等大语言模型基本原理。',
    tags: ['Transformer', '注意力机制', 'Scaling Law'],
  },
  {
    id: 'llm-training',
    emoji: '🏋️',
    title: 'LLM 训练',
    description: '预训练、微调（SFT）与对齐（RLHF / DPO）等训练技术。',
    tags: ['预训练', 'SFT', 'RLHF / DPO'],
  },
  {
    id: 'llm-inference',
    emoji: '🚀',
    title: 'LLM 推理',
    description: '解码策略、KV Cache、量化与推理加速。',
    tags: ['解码策略', 'KV Cache', '量化'],
  },
  {
    id: 'agents',
    emoji: '🤖',
    title: 'Agent 开发',
    description: '工具调用、规划、记忆与多智能体协作。',
    tags: ['ReAct', 'MCP', '多智能体'],
  },
  {
    id: 'models',
    emoji: '🏛️',
    title: '基座模型',
    description: '主流大模型的版本演进路径与开源基座架构解读：GPT、Claude、Gemini 各自怎么演进，Gemma、Qwen 内部怎么设计。',
    tags: ['版本演进', 'Gemma 4', 'Qwen3.8'],
  },
  {
    id: 'jev',
    emoji: '⚡',
    title: 'Jev 模型',
    description: 'Jev（System One 模型）是什么、怎么用、有哪些模型可选，以及 RLCD 训练原理。',
    tags: ['System One', 'Choice / Score / Noul', 'RLCD'],
  },
];

const FEATURES = [
  {
    emoji: '🧭',
    title: '原理深挖',
    description: '不止 How，更讲 Why。用直觉化的方式拆解模型内部机制。',
  },
  {
    emoji: '🛠️',
    title: '实践导向',
    description: '可复现的代码、流程与踩坑记录，读完就能上手。',
  },
  {
    emoji: '🔄',
    title: '持续更新',
    description: '跟进开源社区最新进展，内容随技术演进迭代。',
  },
];

function Aurora() {
  return (
    <div className={styles.aurora} aria-hidden="true">
      <div className={clsx(styles.blob, styles.blob1)} />
      <div className={clsx(styles.blob, styles.blob2)} />
      <div className={clsx(styles.blob, styles.blob3)} />
      <div className={styles.gridBg} />
    </div>
  );
}

function Terminal() {
  return (
    <div className={styles.terminal}>
      <div className={styles.terminalHeader}>
        <span className={clsx(styles.dot, styles.dotRed)} />
        <span className={clsx(styles.dot, styles.dotYellow)} />
        <span className={clsx(styles.dot, styles.dotGreen)} />
        <span className={styles.terminalTitle}>huangyedi@blog — zsh</span>
      </div>
      <div className={styles.terminalBody}>
        <p>
          <span className={styles.tPrompt}>$</span> pip install flash-linear-attention
        </p>
        <p className={styles.tDim}>
          ✓ GDN kernels ready · Triton 3.2
        </p>
        <p>
          <span className={styles.tPrompt}>$</span> python train_lora.py --base qwen3.8-27b
        </p>
        <p className={styles.tDim}>▸ 48 GDN + 16 attn · loss 1.83 → 0.42</p>
        <p className={styles.tDim}>▸ ckpt saved · LoRA r16 · 0.8 GiB</p>
        <p>
          <span className={styles.tPrompt}>$</span>{' '}
          <span className={styles.tCursor}>▊</span>
        </p>
      </div>
    </div>
  );
}

function Hero() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <header className={styles.hero}>
      <Aurora />
      <div className={clsx('container', styles.heroInner)}>
        <div className={styles.heroText}>
          <span className={styles.heroBadge}>
            🚀 AI 主题博客 · 全新改版上线
          </span>
          <Heading as="h1" className={clsx('hero__title', styles.heroTitle)}>
            {siteConfig.title}
          </Heading>
          <p className={styles.heroSubtitle}>
            {siteConfig.tagline}
            深入原理，动手实践，一起搞懂 AI 的底层逻辑。
          </p>
          <div className={styles.heroButtons}>
            <Link className={clsx('button', styles.btnPrimary)} to="/llm-basics">
              开始阅读 →
            </Link>
            <Link
              className={clsx('button', styles.btnGhost)}
              href="https://github.com/huangyedi2012">
              GitHub
            </Link>
          </div>
        </div>
        <div className={styles.heroVisual}>
          <Terminal />
        </div>
      </div>
    </header>
  );
}

function TopicCard({topic}) {
  return (
    <Link className={clsx('card', styles.topicCard)} to={`/${topic.id}`}>
      <div className="card__header">
        <Heading as="h2" className={styles.topicTitle}>
          <span className={styles.topicEmoji}>{topic.emoji}</span> {topic.title}
        </Heading>
      </div>
      <div className="card__body">
        <p>{topic.description}</p>
        <div className={styles.tagRow}>
          {topic.tags.map((tag) => (
            <span key={tag} className={styles.tag}>
              {tag}
            </span>
          ))}
        </div>
        <span className={styles.readMore}>阅读主题 →</span>
      </div>
    </Link>
  );
}

function Features() {
  return (
    <section className={styles.features}>
      <div className="container">
        <div className={styles.featureGrid}>
          {FEATURES.map((f) => (
            <div key={f.title} className={styles.featureItem}>
              <span className={styles.featureEmoji}>{f.emoji}</span>
              <h3 className={styles.featureTitle}>{f.title}</h3>
              <p className={styles.featureDesc}>{f.description}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

function GithubCta() {
  return (
    <section className={styles.ctaSection}>
      <div className="container">
        <div className={styles.ctaBox}>
          <div>
            <h3 className={styles.ctaTitle}>在 GitHub 上关注本站</h3>
            <p className={styles.ctaDesc}>
              所有文章内容开源，发现错误或想补充内容欢迎提 Issue / PR。
            </p>
          </div>
          <Link
            className={clsx('button', styles.btnPrimary)}
            href="https://github.com/huangyedi2012/huangyedi2012.github.io">
            ⭐ 访问仓库
          </Link>
        </div>
      </div>
    </section>
  );
}

export default function Home() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <Layout title="首页" description={siteConfig.tagline}>
      <Hero />
      <main>
        <section className={styles.topics}>
          <div className="container">
            <Heading as="h2" className={styles.sectionTitle}>
              探索主题
            </Heading>
            <div className={styles.topicGrid}>
              {TOPICS.map((topic) => (
                <TopicCard key={topic.id} topic={topic} />
              ))}
            </div>
          </div>
        </section>
        <Features />
        <GithubCta />
      </main>
    </Layout>
  );
}
