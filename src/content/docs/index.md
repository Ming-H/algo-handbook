---
title: 算法手册
description: 近十年算法工程师的知识体系
template: splash
hero:
  name: 算法手册
  tagline: 近十年算法工程师的知识体系——从地基基础到算法知识到应用与经验，一套面向面试与实战的在线书
  actions:
    - text: 从第一卷开始读
      link: /algo-handbook/vol1-basics/ch01-dsa/
      variant: primary
    - text: 机器学习
      link: /algo-handbook/vol2-algorithms/ch02-ml/
      variant: secondary
    - text: 搜广推
      link: /algo-handbook/vol3-applications/ch06-ads-rec/
      variant: secondary
---

import { Card, CardGrid } from '@astrojs/starlight/components';

全书三卷，对应算法岗面试的三轮环节：

<CardGrid stagger>
  <Card title="第一卷 · 地基基础" icon="terminal">
    数据结构与算法、概率统计、SQL与大数据。笔试手撕的弹药库，18 张套路卡。
  </Card>
  <Card title="第二卷 · 算法知识" icon="open-book">
    机器学习、深度学习、大模型原理、因果推断。原理八股的主战场，67 张知识卡。
  </Card>
  <Card title="第三卷 · 应用与经验" icon="rocket">
    搜广推、用户增长、LLM应用与Agent。项目深挖的底牌，48 张实战卡。
  </Card>
</CardGrid>

## 这本书怎么用

- **每张卡固定六段**：一句话结论 → 直觉解释 → 核心内容 → 面试怎么问 → 常见坑 → 延伸
- **面试前**：按章导读的"面试怎么考"定向复习，卡片里"面试怎么问"按是什么/为什么/怎么办梯度组织
- **日常**：全文搜索（右上角）直达任意概念

## 关于作者

近十年算法工程师，走过广告、增长、大模型应用三段路。这本手册是个人知识体系的公开整理，边写边校，欢迎 [GitHub 提issue](https://github.com/Ming-H/algo-handbook/issues) 指错。
