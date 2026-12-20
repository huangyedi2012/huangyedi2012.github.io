import React from 'react';
import {useLocation} from '@docusaurus/router';
import DropdownNavbarItem from '@theme/NavbarItem/DropdownNavbarItem';

// 与 docusaurus.config.js 中各 docs 实例的 routeBasePath 保持一致
const TOPICS = [
  {id: 'llm-basics', label: 'LLM 基础'},
  {id: 'llm-training', label: 'LLM 训练'},
  {id: 'llm-inference', label: 'LLM 推理'},
  {id: 'agents', label: 'Agent 开发'},
  {id: 'models', label: '基座模型'},
  {id: 'jev', label: 'Jev 模型'},
];

// 「主题」下拉菜单：进入某个主题后，菜单标题显示为该主题名
export default function TopicDropdown(props) {
  const {pathname} = useLocation();
  const active = TOPICS.find(
    (t) => pathname === `/${t.id}` || pathname.startsWith(`/${t.id}/`),
  );
  const items = TOPICS.map((t) => ({
    label: t.label,
    to: `/${t.id}`,
    active: active?.id === t.id,
  }));
  return (
    <DropdownNavbarItem
      {...props}
      label={active ? active.label : '主题'}
      items={items}
      className={active ? 'navbar__link--active' : undefined}
    />
  );
}
