import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import mdx from '@astrojs/mdx';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { sidebar } from './sidebar.generated.mjs';

export default defineConfig({
  site: 'https://ming-h.github.io',
  base: '/algo-handbook',
  integrations: [
    starlight({
      title: '算法手册',
      description: '近十年算法工程师的知识体系——机器学习、深度学习、大模型、因果推断、搜广推、用户增长与 Agent',
      locales: {
        root: { lang: 'zh-CN', label: '简体中文' },
      },
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/Ming-H/algo-handbook',
        },
      ],
      customCss: ['./src/styles/custom.css', './src/styles/demos.css'],
      editLink: {
        baseUrl: 'https://github.com/Ming-H/algo-handbook/edit/main/src/content/docs',
      },
      tableOfContents: {
        minHeadingLevel: 2,
        maxHeadingLevel: 3,
      },
      pagination: true,
      lastUpdated: false,
      components: {
        Header: './src/components/Header.astro',
      },
      sidebar,
    }),
    // 必须排在 starlight() 之后：Starlight 内置的 astro-expressive-code 要求先于 mdx() 注册
    mdx(),
  ],
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex],
    }),
  },
});
