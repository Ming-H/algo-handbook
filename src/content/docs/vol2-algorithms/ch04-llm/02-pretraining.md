---
title: 预训练范式：Bert与GPT分野
description: MLM vs CLM、双向理解 vs 自回归生成——为什么最后是GPT路线赢了
---

# 预训练范式：Bert与GPT分野

> 一句话：Bert用掩码语言模型（MLM）做双向理解，GPT用因果语言模型（CLM）做自回归生成——理解任务上Bert占优，但生成+规模化的天平最终倒向GPT。

## 直觉解释

完形填空（Bert：挖空猜词，前后文都看）和接龙（GPT：从左到右逐词续写）。填空适合当"理解器"（分类/抽取/检索），接龙天然是"生成器"。2018年填空是主流，2020年之后接龙一统江湖——因为**接龙的能力上限随规模持续上涨，且和下游生成任务无缝衔接**。

## 核心内容

**Bert的MLM**：随机mask 15%的token让模型预测。双向注意力（每层self-attention不分方向）→ 每个位置都能看到全句。配套NSP（下一句预测，后来被证明没用，RoBERTa删掉）。预训练后**接分类头微调**是标准用法。位置编码用可学习绝对位置。

**GPT的CLM**：$P(x_t|x_{<t})$ 逐词预测，只有解码器（带mask的self-attention）。三个先天优势：

1. **训练目标=使用方式**：预训练就是在生成，对话/续写零切换
2. **数据无上限**：任何文本都是天然训练样本（Bert要人工挖空）；互联网万亿token随便吃——这正是Scaling Law的燃料
3. **Few-shot能力涌现**：大CLM学会了"看几个例子就照着做"（in-context learning），很多任务不用微调

**理解任务的补救**：GPT路线做理解靠"把分类改写成生成"（让模型回答A/B/C）。加双向变体（Prefix-LM：前段双向、后段单向，如GLM/T5的编码-解码）——但主流大模型几乎全是Causal Decoder，简单统一胜过局部最优。

**三架构一句话**（面试常考的对照）：Encoder-only（Bert，理解）/ Decoder-only（GPT，生成） / Encoder-Decoder（T5，翻译式任务）——现代LLM默认Decoder-only。

**预训练吃什么**：网页+书籍+代码+论文的清洗混合，数据配比和去重是核心工艺（比模型结构更影响效果，Chinchilla的观点之一）。

## 面试怎么问

- Bert和GPT的预训练目标区别？→ MLM挖空双向 vs CLM逐词单向
- 为什么Decoder-only成了主流？→ 目标统一天然生成、数据无限、ICL涌现
- MLM的缺点？→ 挖空与生成任务不匹配（mask符号训练时见过、使用时没有）、只有15%位置有监督信号
- Bert为什么不适合生成？→ 双向注意力看不到"因果约束"，生成时要改架构

## 常见坑

- "Bert效果不如GPT"——纯理解任务（抽取/检索/分类）小模型下Bert系至今能打且便宜
- 忽略NSP被RoBERTa证伪这段历史——被问到"Bert哪些设计后来被推翻"能接住

## 延伸

- 前置结构：[第3章·Transformer](/vol2-algorithms/ch03-dl/12-transformer/)
- 规模化的规律：[Scaling Law与涌现](/vol2-algorithms/ch04-llm/03-scaling-emergence/)
