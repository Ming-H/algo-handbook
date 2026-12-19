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

// 同时支持 .md 与 .mdx（ch08 部分小节为 .mdx 以嵌入交互演示组件）
const isContentFile = (f) => /\.mdx?$/.test(f) && !/^index\.mdx?$/.test(f);
const stripExt = (f) => f.replace(/\.mdx?$/, '');

function getTitle(filePath) {
  const text = fs.readFileSync(filePath, 'utf8');
  const m = text.match(/^title:\s*(.+)$/m);
  return m ? m[1].trim().replace(/^['"]|['"]$/g, '') : stripExt(path.basename(filePath));
}

// 章导读文件：index.md 或 index.mdx 任一存在
function findChapterIndex(dirPath) {
  for (const name of ['index.md', 'index.mdx']) {
    const p = path.join(dirPath, name);
    if (fs.existsSync(p)) return p;
  }
  return null;
}

const sidebar = VOLUMES.map((vol) => {
  const volPath = path.join(docsDir, vol.dir);
  const chapters = fs.readdirSync(volPath)
    .filter((d) => d.startsWith('ch') && fs.statSync(path.join(volPath, d)).isDirectory())
    .sort();

  const items = chapters.map((ch) => {
    const chPath = path.join(volPath, ch);
    const files = fs.readdirSync(chPath)
      .filter(isContentFile)
      .sort();

    // 章导读（index.md/.mdx）本身作为该组第一项，标签改为"章导读"避免与组标题重复
    const items = [
      { label: '章导读', slug: `${vol.dir}/${ch}` },
      ...files.map((f) => ({
        label: getTitle(path.join(chPath, f)),
        slug: `${vol.dir}/${ch}/${stripExt(f)}`,
      })),
    ];

    const chIndex = findChapterIndex(chPath);
    return { label: chIndex ? getTitle(chIndex) : ch, collapsed: false, items };
  });

  return { label: vol.label, items };
});

const out = `// 由 scripts/gen-sidebar.mjs 生成，勿手改；内容变动后运行 npm run gen:sidebar
export const sidebar = ${JSON.stringify(sidebar, null, 2)};
`;

fs.writeFileSync(path.join(root, 'src/sidebar.generated.mjs'), out);
const total = sidebar.reduce((s, v) => s + v.items.reduce((a, c) => a + c.items.length, 0), 0);
console.log(`sidebar.generated.mjs 已生成：${sidebar.length} 卷 / ${total} 页`);
sidebar.forEach((v) => console.log(`  ${v.label}: ${v.items.length} 章`));
