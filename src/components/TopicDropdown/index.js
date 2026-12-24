import React from 'react';
import {useLocation} from '@docusaurus/router';
import DropdownNavbarItem from '@theme/NavbarItem/DropdownNavbarItem';
import {useWindowSize} from '@docusaurus/theme-common/internal';
import {TOPICS} from '@site/src/data/topics';

// 「主题」下拉菜单：
// 主题清单来自 src/data/topics.js（与 docusaurus.config.js 中各 docs 实例的
// routeBasePath 对应），顺序与配置、页脚、首页卡片天然一致；
// 桌面端——标题显示当前主题名（本文件上层 wrapper 已把激活态样式去掉，此处不再加）；
// 移动端抽屉——固定显示「主题」，避免与当前主题的文档条目重名混淆，当前主题在列表里高亮
export default function TopicDropdown(props) {
  const {pathname} = useLocation();
  const windowSize = useWindowSize();
  const mobile = windowSize === 'mobile';
  const active = TOPICS.find(
    (t) => pathname === `/${t.id}` || pathname.startsWith(`/${t.id}/`),
  );
  const items = TOPICS.map((t) => ({
    label: t.label,
    to: `/${t.id}`,
    active: active?.id === t.id,
    className:
      mobile && active?.id === t.id
        ? 'topic-dropdown__item--active'
        : undefined,
  }));
  return (
    <DropdownNavbarItem
      {...props}
      label={mobile || !active ? '主题' : active.label}
      items={items}
      className={!mobile && active ? 'navbar__link--active' : undefined}
    />
  );
}
