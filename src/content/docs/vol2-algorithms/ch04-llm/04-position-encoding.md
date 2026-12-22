---
title: 位置编码演化
description: 从正弦到可学习到 RoPE——注意力不识顺序，位置全靠编码
---

> 一句话：self-attention 对顺序无感，位置信息全靠编码注入——绝对（正弦/可学习）→ 相对（XL）→ 旋转（RoPE，现代标配），演化的主线是“相对位置表达+长度外推”。

## 直觉解释

给每个 token 发工牌：早期工牌只写绝对座位号（“我是第 7 个”），换个会场（长文本）号段就乱了；RoPE 的工牌写的是“与对方的相对距离”，还自带“远了对注意力自动衰减”的性质：大厅再长也能用。

## 核心内容

**三代演化**：

1. **正弦编码（原版 Transformer）**：每个位置一个固定三角函数向量。优点：不同位置不同、连续平滑、任意相对位置可由线性组合表达、**理论上可外推到没见过的长度**（实际上效果一般）
2. **可学习绝对编码（Bert/GPT-2）**：位置当词表查表学。简单有效，但**训多长就只能用多长**，外推为零
3. **RoPE 旋转位置编码（现代主流：LLaMA/Qwen/DeepSeek 全系）**：把 q、k 向量看成复数，按位置**旋转**角度再做点积：点积结果只依赖**相对位置差**（旋转差），相对性内嵌进注意力计算，不需要改架构

**RoPE 为什么赢**：

- 相对位置天然表达（绝对编码要靠模型自己学出相对关系）
- 配合**外推技巧**即可扩上下文：NTK-aware scaling（调旋转基频）、YaRN（分段插值+attention 温度补偿）：Llama-2 4K → 4 倍到 16K 不重训，效果基本保住：这是“128K 上下文”那类宣传的技术底座

**ALiBi 备选**（BLOOM 用）：不编码，直接给注意力分数按距离加线性惩罚：离得远扣分。极简、外推好，但表达力弱于 RoPE。

**和长上下文的关系**：位置编码解决“怎么表达位置”，长度瓶颈还有注意力复杂度和外推质量两关：下一张卡接棒。

## 面试怎么问

- 为什么需要位置编码？→ 注意力置换不变，顺序要显式注入（第 3 章的知识回收）
- 正弦编码的优缺点？→ 可表达相对+理论外推 vs 实际外推一般
- RoPE 的核心思想？→ q/k 按位置旋转，点积只含相对位置差
- 上下文窗口怎么扩？→ 位置插值/NTK/YaRN，改 RoPE 的基频不用重训

## 常见坑

- 说 RoPE 时只答“旋转”不说**相对性从哪来**（旋转角相减），这是考点本体
- 把外推想成免费的：插值有代价（长文本中间信息检索能力下降，"lost in the middle“现象）

## 延伸

- 编码之上的长度之战：[长上下文](/vol2-algorithms/ch04-llm/05-long-context/)
- 前置：为什么注意力无序：[第 3 章·Attention](/vol2-algorithms/ch03-dl/11-attention/)

## 小结

位置编码从绝对走向相对：正弦是端到端学习的先声，可学习绝对编码简单但零外推，RoPE 以旋转统一了相对性与注意力兼容性，ALiBi 用线性偏置换取近乎免费的外推。选型看场景：短文本随意、长外推选 ALiBi、当代主干默认 RoPE。

## 参考文献

1. Su J, Lu Y, Pan S, et al. RoFormer: enhanced transformer with rotary position embedding[EB/OL]. (2021-04-20)[2026-12-22]. https://arxiv.org/abs/2104.09864.
2. Press O, Smith N, Lewis M. Train short, test long: attention with linear biases enables input length extrapolation[EB/OL]. (2021-08-28)[2026-12-22]. https://arxiv.org/abs/2108.12409.
3. Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017: 5998-6008.
