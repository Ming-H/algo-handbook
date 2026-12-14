# 算法手册（algo-handbook）

> 近十年算法工程师的知识体系，一本面向面试与实战的在线书。
> 📘 在线阅读：https://ming-h.github.io/algo-handbook/

三卷八章，对应算法岗面试的三轮环节：

| 卷 | 章 | 定位 |
|---|---|---|
| 第一卷 · 地基基础 | 第1章 数据结构与算法（含概率统计/SQL与大数据） | 笔试手撕 |
| 第二卷 · 算法知识 | 第2章 机器学习 / 第3章 深度学习 / 第4章 大模型原理 / 第5章 因果推断 | 原理八股 |
| 第三卷 · 应用与经验 | 第6章 搜广推 / 第7章 用户增长 / 第8章 LLM应用与Agent | 项目深挖 |

## 技术栈

[Astro](https://astro.build) + [Starlight](https://starlight.astro.build)，亮暗双主题、Pagefind 全文搜索、KaTeX 数学公式，GitHub Pages + Actions 自动部署（push 到 main 即上线）。

## 本地开发

```bash
npm install
npm run dev        # http://localhost:4321/algo-handbook/
```

## 内容维护

- 知识卡在 `src/content/docs/vol{1,2,3}-*/ch*/`，每张卡六段式：一句话结论 / 直觉解释 / 核心内容 / 面试怎么问 / 常见坑 / 延伸
- 新增或移动内容后：`npm run gen:sidebar` 重新生成侧栏，再提交
- 设计文档在 `docs/plans/`，原始素材归档在 `drafts/`

## License

内容仅供学习参考，转载请注明出处。
