---
title: 解码策略
description: 模型只给分布、解码定风格——温度改熵的数学、top-k 与 top-p 的固定/自适应宽度、beam 的适用边界、重复惩罚、T=0 仍随机的浮点原因——生成手感的六根旋钮
---

模型每步只给下一 token 的概率分布，**怎么挑是解码策略的事**：同一模型、六根旋钮、完全不同的手感。核心张力：**稳（确定性）vs 活（多样性）**。

## 10.1 确定性与随机性两族

**greedy**：每步取最大，快而稳，**复读机循环**高发。**beam search**：维护 $k$ 条候选路径取整体最优，适合翻译/摘要等**有标准答案**的任务；开放对话产出“正确的废话”。**温度**：logits 除 $T$ 再 softmax，数学上是改分布的**熵**：$T < 1$ 变尖（保守）、$T > 1$ 变平（放飞）。**top-k**：固定前 $k$ 个候选内采样。**top-p**（核采样）：累计概率达 $p$ 的最小集合内采样，**自适应宽度**（模型自信时候选自动窄）；开放生成的事实标准（$p = 0.9$ 起步）。Holtzman 等（2020）的判例值得记住：beam search 在开放生成上产出“正确的废话”（高似然的组合往往乏味重复），人类文本的似然其实不高——**最大化似然与生成质量在开放任务上是脱钩的**，这是核采样取代 beam 的实证依据。**重复惩罚**：已出现 token 的 logits 打折，治复读。

## 10.2 实用默认值与 T=0 之谜

**表 4-6　解码参数的实用默认值**

| 场景 | 配置 |
|---|---|
| 代码/数学/抽取 | $T = 0$–0.2（或 greedy） |
| 常规问答 | $T = 0.3$–0.7 + top-p 0.9 |
| 创意写作 | $T = 0.8$–1.0 + top-p 0.95 |
| 复读出现 | repetition penalty 1.1–1.2 |

**T=0 仍不完全确定**：batch 内 padding/并行 kernel 的浮点非结合性使边缘 logits 微抖，工程现象，知道的人不多（加分项）。

## 10.3 数值演算示例

**温度的一步**：logits $(2.0, 1.0, 0.5)$。$T = 1$：$(0.63, 0.23, 0.14)$；$T = 0.5$（logits 翻倍）：$(0.84, 0.11, 0.04)$，**温度减半，头名概率从 63% 涨到 84%**（熵下降的直读）；$T = 2$：$(0.48, 0.29, 0.23)$（趋平）。**top-p vs top-k**：分布 A（自信：前三 0.9 累计）：top-p 0.9 只留 3 个、top-k 10 留 10 个（混入垃圾）；分布 B（犹豫：前十才 0.85）：top-p 留 10+、top-k 10 恰好，**自适应宽度随分布形状伸缩**。**重复惩罚的一步**：已出现 token 的 logit 2.0、惩罚 1.2 → 2.0/1.2 ≈ 1.67，**首位让贤**；代价：人名/术语被过度惩罚（该重复的不让重复，此即惩罚的误伤面）。

## 10.4 小结

解码是分布到文本的最后一道门：温度管熵、top-k/p 管候选宽度、beam 管路径、惩罚管复读，按任务的“标准答案强度”选稳选活。T=0 的浮点噪声是工程彩蛋。下一节：生成的速度与显存（KV Cache）。

> **面试视角**：“温度在数学上改什么”：logits 除 $T$ 等效缩放后 softmax 的熵，§10.3 的 63%→84% 直读。“top-k 与 top-p 的区别”：固定宽度对自适应宽度，答“候选集随分布形状伸缩”。第二梯队：“beam search 什么时候用”（有标准答案的任务：翻译/摘要）与“为什么开放对话不用”（Holtzman 的似然-质量脱钩判例）。工程彩蛋题“T=0 为什么仍不完全确定”（batch 内并行 kernel 的浮点非结合性）知道的人不多，是天然的加分项。手算题即温度一步的三分布对比。

## 参考文献

1. Holtzman A, Buys J, Du L, et al. The curious case of neural text degeneration（top-p）[C]//International Conference on Learning Representations. 2020.
2. Fan A, Lewis M, Dauphin Y. Hierarchical neural story generation（top-k）[C]//Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics. Melbourne: ACL, 2018: 889-898.
3. OpenAI. API reference: completions（温度与 top_p 的官方口径）[EB/OL]. [2026-12-22]. https://platform.openai.com/docs/api-reference.
