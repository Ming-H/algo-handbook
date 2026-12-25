---
title: 评测基准
description: 三层金字塔——PPL 的同族限制、MMLU 族与数据污染检测、LLM-as-judge 的三偏差与缓解、业务自建评测集的资产思维——模型的考卷体系
---

demo 到生产隔着评测体系。三层金字塔：

**组件级**（单能力，单元测试）、**轨迹级**（Agent 步骤，集成测试）、

**端到端**（任务完成，验收测试）；本节以 LLM 模型的三层为主（Agent 侧见第 8 章评测护栏节）。

## 14.1 PPL 与基准

**PPL**（困惑度）：$\exp(-\tfrac1N\sum\ln P(x_i\mid x_{<i}))$，即“平均分支数”（PPL = 10 即每步在 10 个等可能选项里犹豫）。用途：**同族同 tokenizer** 比语言建模、监控训练；限制：跨 tokenizer 不可比（token 定义不同）、PPL 低 ≠ 回答好。**基准表**：MMLU/MMLU-Pro（英文学科）、CMMLU/C-Eval（中文）、GSM8K/MATH（数学）、HumanEval/MBPP（代码）、GPQA（研究生级防刷）、IFEval（指令遵循）。

## 14.2 榜单三宗罪

**数据污染**（基准题混进训练集，分数是背出来的）：检测 = n-gram 重叠审计 + **改数测试**（改个数字就崩的是背过）。**静态过期**（题刷穿后区分度归零，MMLU→Pro→GPQA 的换血动力）。**选择题偏差**（MCQ ≠ 真实生成能力，会排除法不会写答案）。

## 14.3 LLM-as-judge

强模型按 rubric 给开放回答打分/排序（MT-Bench/AlpacaEval 的默认）。**三偏差**：位置偏好（偏爱第一个答案）、长度偏好（长 = 好）、自我偏好（偏爱自家家族输出）；缓解：换序双向判、长度控制、rubric 细化。

**Arena**（人类 pairwise 投票 Elo）是金标准但贵，judge 是平替。**业务务实路线**：公开基准筛入围 →

**自建业务评测集**（真实 badcase + 边界 case 持续维护）→ 线上 AB，**自建集是团队资产，比刷任何榜值钱**。

## 14.4 数值演算示例

**PPL 的一步**：模型对序列三个 token 的概率 $(0.5, 0.25, 0.8)$，$\ell = -(\ln0.5 + \ln0.25 + \ln0.8)/3 = -(-0.693-1.386-0.223)/3 = 0.767$（三个对数均为负，负负得正），PPL $= e^{0.767} = 2.15$（每步约两个等可能分支）。**污染检测的账**：某模型 MMLU 88 分、改数重测 62，**26 分是背的**（26/88 ≈ 30% 污染率的粗估）。**judge 偏差的实验**：同一对回答 A/B 换序判两轮：A 在前时 A 胜率 65%、A 在后时 45%，**20 个点的位置偏差**；双向取平均后回到 55%（位置偏差相消，回到真实水平附近）。

## 14.5 小结

PPL 管训练监控（同族限制牢记）、基准族管能力面（三宗罪的解毒：污染审计 + 换血 + 生成式评测）、judge 管开放质量（三偏差配缓解）、业务自建集管生死；评测集规模与质量是 LLM 团队的护城河。下一节：训这些模型的算力组织学（分布式）。

> **面试视角**：“PPL 为什么不能跨模型比”：token 定义不同（tokenizer 不同族），只在同族同 tokenizer 内有效；PPL 低不等于回答好。“数据污染怎么检测”答 n-gram 重叠审计加改数测试（改个数字就崩的是背过，§14.4 的 26 分判例）。“LLM-as-judge 的三偏差”：位置、长度、自我偏好，缓解是换序双向判与长度控制。开放题“拿到一个业务场景怎么建评测”按三层答：公开基准筛入围、自建业务集（badcase 资产化）、线上 AB 定生死——自建集是团队资产的判断是区分工程师与调参员的分水岭。

## 参考文献

1. Zheng L, Chiang W L, Sheng Y, et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena[C]//Advances in Neural Information Processing Systems 36. New Orleans: Curran Associates, 2023: 46595-46623.
2. Rein D, Hou B L, Stickland A C, et al. GPQA: a graduate-level Google-proof Q&A benchmark[EB/OL]. (2023-11-20)[2026-12-22]. https://arxiv.org/abs/2311.12022.
3. Chiang W L, Zheng L, Sheng Y, et al. Chatbot Arena: an open platform for evaluating LLMs by human preference[EB/OL]. (2024-03-07)[2026-12-22]. https://arxiv.org/abs/2403.04132.
