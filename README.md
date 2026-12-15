# 算法手册（algo-handbook）

> 近十年算法工程师的知识体系，一本面向面试与实战的在线书——三卷八章 131 节，配 55 张可复现插图、完整推导链与数值演算。
> 📘 在线阅读：https://ming-h.github.io/algo-handbook/

## 目录

| 卷 | 章 | 节数 | 定位 |
|---|---|---|---|
| 第一卷 · 地基基础 | 第1章 数据结构与算法（含概率/SQL与大数据） | 18 | 笔试手撕 |
| 第二卷 · 算法知识 | 第2章 机器学习 / 第3章 深度学习 / 第4章 大模型原理 / 第5章 因果推断 | 67 | 原理八股 |
| 第三卷 · 应用与经验 | 第6章 搜广推 / 第7章 用户增长 / 第8章 LLM应用与Agent | 48 | 项目深挖 |

三卷对应算法岗面试的三轮环节。每节固定结构：一句话结论 → 直觉解释 → 核心内容（完整推导）→ 数值演算（可手算复现）→ 习题 → 参考文献。

## 技术栈

[Astro](https://astro.build) + [Starlight](https://starlight.astro.build)，亮暗双主题、Pagefind 全文搜索、KaTeX 数学公式、55 张 matplotlib 可复现插图（`scripts/gen-figures.py` 统一生成），GitHub Pages + Actions 自动部署。

## 本地开发

```bash
npm install
npm run dev              # http://localhost:4321/algo-handbook/
npm run gen:sidebar      # 内容变动后重新生成侧栏
```

## 内容维护

- 知识内容在 `src/content/docs/vol{1,2,3}-*/ch*/`
- 插图脚本在 `scripts/gen-figures.py`（单文件管理全书 55 张 SVG）
- 设计文档在 `docs/plans/`，原始素材归档在 `drafts/`

## License

内容仅供学习参考，转载请注明出处。
