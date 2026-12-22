---
title: 预训练范式：Bert 与 GPT 区别
description: MLM 完形填空与 CLM 接龙的两种形态——训练目标即使用方式、数据无上限的规模化优势、in-context learning 的涌现、NSP 的证伪、三架构对照——2018–2020 的路线之战
---

Bert 用**掩码语言模型**（MLM）做双向理解，GPT 用

**因果语言模型**（CLM）做自回归生成——2018 年填空是主流，2020 后接龙一统江湖（图 4-2）。这场路线之战的胜负判据值得逐条推演。

![图 4-2 Bert 与 GPT](./assets/bert-gpt.svg)

## 2.1 两种任务形态

**Bert 的 MLM**：随机 mask 15% 的 token 让模型预测：双向注意力（每层不分方向）、每个位置看全句；预训练后接分类头微调。附带 NSP（下一句预测）被 RoBERTa 证伪删除："Bert 哪些设计后来被推翻“的考点。**GPT 的 CLM**：$P(x_t\mid x_{<t})$ 逐词预测：只有解码器（因果 mask）；**训练目标 = 使用方式**（预训练就是在生成，对话续写零切换）。

## 2.2 GPT 胜出的三条理由

**其一，数据无上限**：任何文本都是 CLM 的天然训练样本（Bert 要人工挖空），互联网万亿 token 随便吃，**Scaling Law 的燃料**。**其二，任务即生成**：对话/续写/代码与 CLM 无缝衔接；Bert 做生成要改架构。**其三，ICL 涌现**：大 CLM 学会“看几个例子就照着做”（in-context learning），**很多任务不用微调**（GPT-3 的震撼）。理解任务的补救：GPT 把分类改写成生成（“回答 A/B/C"），大模型时代的默认。

## 2.3 三架构与后续

**三架构对照**：Encoder-only（Bert，理解）/ Decoder-only（GPT，生成）/ Encoder-Decoder（T5，翻译式），**现代 LLM 默认 Decoder-only**（简单统一胜过局部最优；Prefix-LM 的双向变体如 GLM 是折中尝试）。**预训练吃什么**：网页 + 书籍 + 代码 + 论文的清洗混合：**数据配比与去重是核心工艺**（比结构更影响效果：Chinchilla 的观点）。

## 2.4 数值演算示例

**MLM 的 15% 账**：序列长 512、mask 15% ≈ 77 个监督信号/条；CLM：511 个（每个位置都是预测点），**单位数据的监督密度 CLM 是 MLM 的 6.6 倍**（数据效率的一角；MLM 支持更大 batch 内并行但总量吃亏）。**预训练-微调 vs 零样本的换算**：Bert 时代做情感分类需标注 5 万条微调；GPT-3 时代 "Classify: ... Output positive/negative" 零样本即达可用：**标注成本的消除是范式级转移**。**mask 符号的分布偏移**：训练时模型见 [MASK]（15% 位置），微调/使用时没有：Bert 的固有裂缝之一（RoBERTa 以动态 mask 缓解）。

## 2.5 小结

任务形态决定模型形态：MLM 双向理解强但数据受限、CLM 生成原生且燃料无限：规模化时代的三条理由（数据、任务、ICL）让 Decoder-only 一统。理解任务改写为生成、数据工艺重于结构：这是第 3 卷（第 4 卷的前身）到本卷的范式交接。下一节：规模化本身的规律。

## 参考文献

1. Kaplan J, McCandlish S, Henighan T, et al. Scaling laws for neural language models[EB/OL]. (2020-01-23)[2026-12-22]. https://arxiv.org/abs/2001.08361.
2. Hoffmann J, Borgeaud S, Mensch A, et al. Training compute-optimal large language models[EB/OL]. (2022-03-29)[2026-12-22]. https://arxiv.org/abs/2203.15556.
3. Schaeffer R, Miranda B, Koyejo S. Are emergent abilities of large language models a mirage?[C]//Advances in Neural Information Processing Systems 36. New Orleans: Curran Associates, 2023: 55565-55581.
