import React from 'react';
import NavbarItem from '@theme-original/NavbarItem';
import TopicDropdown from '@site/src/components/TopicDropdown';

// 把 label 为「主题」的静态 dropdown 换成动态组件：
// 进入某个主题后，菜单标题显示为该主题名
const TOPICS_DROPDOWN_LABEL = '主题';

export default function NavbarItemWrapper(props) {
  if (props.type === 'dropdown' && props.label === TOPICS_DROPDOWN_LABEL) {
    return <TopicDropdown {...props} />;
  }
  return <NavbarItem {...props} />;
}
