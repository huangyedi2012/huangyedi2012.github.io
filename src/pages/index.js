import clsx from 'clsx';
import Link from '@docusaurus/Link';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import Layout from '@theme/Layout';
import Heading from '@theme/Heading';
import styles from './index.module.css';

// 主题目录：新增主题时加一条即可自动出现在首页
const TOPICS = [
  {
    id: 'llm',
    emoji: '🧠',
    title: 'LLM 原理与实践',
    description: 'LLM 基础原理、训练（预训练 / 微调 / 对齐）、推理加速与 Agent 相关内容。',
    tags: ['Transformer', '预训练', '推理', 'Agent'],
  },
  {
    id: 'jev',
    emoji: '⚡',
    title: 'JEV 模型',
    description: 'JEV（System One 模型）的基本用法与开源训练原理。',
    tags: ['System One', '用法', '训练原理'],
  },
];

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
            <span key={tag} className={`badge badge--secondary ${styles.tag}`}>
              {tag}
            </span>
          ))}
        </div>
      </div>
    </Link>
  );
}

export default function Home() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <Layout
      title="首页"
      description="AI 主题博客：LLM / JEV 及更多">
      <header className={clsx('hero', styles.heroBanner)}>
        <div className="container">
          <span className={styles.heroBadge}>🚀 AI 主题博客 · 持续更新中</span>
          <Heading as="h1" className={clsx('hero__title', styles.heroTitle)}>
            {siteConfig.title}
          </Heading>
          <p className={clsx('hero__subtitle', styles.heroSubtitle)}>
            {siteConfig.tagline}
          </p>
        </div>
      </header>
      <main>
        <section className={styles.topics}>
          <div className="container">
            <Heading as="h2" className={styles.sectionTitle}>
              主题
            </Heading>
            <div className={styles.topicGrid}>
              {TOPICS.map((topic) => (
                <TopicCard key={topic.id} topic={topic} />
              ))}
            </div>
          </div>
        </section>
      </main>
    </Layout>
  );
}
