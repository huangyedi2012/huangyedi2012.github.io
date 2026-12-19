#!/usr/bin/env node
/**
 * npm run deploy [-- "自定义提交信息"]
 *
 * 提交所有改动并推送到 main，由 GitHub Actions 自动构建并发布到 GitHub Pages。
 * （不使用 docusaurus deploy 的 gh-pages 模式，避免与 Actions 工作流冲突）
 */
import {execSync} from 'node:child_process';

const sh = (cmd) => execSync(cmd, {encoding: 'utf8'}).trim();

try {
  // 前置检查：必须已配置远程仓库
  try {
    sh('git remote get-url origin');
  } catch {
    console.error('✗ 尚未配置远程仓库，请先执行：');
    console.error('    git remote add origin git@github.com:huangyedi2012/huangyedi2012.github.io.git');
    process.exit(1);
  }

  const branch = sh('git rev-parse --abbrev-ref HEAD');
  if (branch !== 'main') {
    console.error(`✗ 当前分支是 ${branch}，请在 main 分支上执行部署（CI 只部署 main）`);
    process.exit(1);
  }

  console.log('▸ 暂存所有改动…');
  sh('git add -A');

  // 没有新改动时不用空提交，但仍然推送一次以对齐远端
  const hasChanges = sh('git diff --cached --quiet >/dev/null 2>&1; echo $?') !== '0';
  if (hasChanges) {
    const message = process.argv.slice(2).join(' ') || `deploy: site update ${new Date().toISOString()}`;
    console.log(`▸ 提交：${message}`);
    sh(`git commit -m ${JSON.stringify(message)}`);
  } else {
    console.log('▸ 没有新改动，跳过提交');
  }

  console.log('▸ 推送到 origin/main…');
  sh('git push origin main');
  console.log('✓ 已推送，GitHub Actions 将自动构建并发布到 https://huangyedi2012.github.io');
} catch (err) {
  console.error('✗ 部署失败：');
  console.error(err.stderr || err.message);
  process.exit(1);
}
