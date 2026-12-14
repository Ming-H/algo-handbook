// 从 src/content/docs 目录结构生成 sidebar.generated.mjs
// 用法：npm run gen:sidebar（内容变动后重跑）
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const docsDir = path.join(root, 'src/content/docs');

const VOLUMES = [
  { dir: 'vol1-basics', label: '第一卷 · 地基基础' },
  { dir: 'vol2-algorithms', label: '第二卷 · 算法知识' },
  { dir: 'vol3-applications', label: '第三卷 · 应用与经验' },
];

function getTitle(filePath) {
  const text = fs.readFileSync(filePath, 'utf8');
  const m = text.match(/^title:\s*(.+)$/m);
  return m ? m[1].trim().replace(/^['"]|['"]$/g, '') : path.basename(filePath, '.md');
}

const sidebar = VOLUMES.map((vol) => {
  const volPath = path.join(docsDir, vol.dir);
  const chapters = fs.readdirSync(volPath)
    .filter((d) => d.startsWith('ch') && fs.statSync(path.join(volPath, d)).isDirectory())
    .sort();

  const items = chapters.map((ch) => {
    const chPath = path.join(volPath, ch);
    const files = fs.readdirSync(chPath)
      .filter((f) => f.endsWith('.md') && f !== 'index.md')
      .sort();

    // 章导读（index.md）本身作为该组第一项
    const items = [
      { label: getTitle(path.join(chPath, 'index.md')), slug: `${vol.dir}/${ch}` },
      ...files.map((f) => ({
        label: getTitle(path.join(chPath, f)),
        slug: `${vol.dir}/${ch}/${f.replace(/\.md$/, '')}`,
      })),
    ];

    return { label: getTitle(path.join(chPath, 'index.md')), collapsed: false, items };
  });

  return { label: vol.label, items };
});

const out = `// 由 scripts/gen-sidebar.mjs 生成，勿手改；内容变动后运行 npm run gen:sidebar
export const sidebar = ${JSON.stringify(sidebar, null, 2)};
`;

fs.writeFileSync(path.join(root, 'sidebar.generated.mjs'), out);
const total = sidebar.reduce((s, v) => s + v.items.reduce((a, c) => a + c.items.length, 0), 0);
console.log(`sidebar.generated.mjs 已生成：${sidebar.length} 卷 / ${total} 页`);
sidebar.forEach((v) => console.log(`  ${v.label}: ${v.items.length} 章`));
