---
title: Transformer
description: 六层编码六层解码、位置编码补顺序、残差归一化打底——大模型时代的地基
---

# Transformer

> 一句话：去掉递归，纯用self-attention+FFN堆出编码器解码器，用位置编码补回顺序信息——并行性和长程依赖双赢，现代大模型的地基。

## 直觉解释

RNN像逐字读书的人（串行、慢、读后面忘前面），Transformer像把整页纸摊开同时扫读（并行、任意两词直接连线）。代价是"摊开"丢了字的位置信息——所以要先给每个字贴上座位号（位置编码）。

## 核心内容

**整体结构**：Encoder 6块 + Decoder 6块。

- 编码器块：多头self-attention → FFN，各配残差连接+LayerNorm（Pre/Post两种摆法）
- 解码器块：带mask的self-attention（看不见未来）→ cross-attention（Q来自解码器、K/V来自编码器输出）→ FFN
- 解码逐词生成：翻到第i+1个词时用mask遮住i+1之后的位置

**工作流水线**：词embedding + 位置embedding相加 → 编码器出上下文矩阵 → 解码器逐位生成时通过cross-attention按需取用。

**为什么要位置编码**：self-attention对输入顺序天然无感（打乱输入输出不变），序列信息必须显式注入。正弦版本的好处：不同位置编码不同（可区分）、连续（相邻位置平滑变化）、相对位置可通过线性组合表达、能外推到没见过的长度。

**多头机制**：多组独立QKV投影并行做attention再拼接——每个头在不同子空间学不同的关注模式（句法头/指代头……），集成效应。

**残差+LN为什么必须有**：纯attention堆深同样会退化，ResNet的配方平移过来——梯度直通+分布稳定。

**Pre-Norm vs Post-Norm（当代高频题）**：Post-Norm（原版）把LN放残差之后，效果上限高但深了难训；Pre-Norm把LN放子层之前，梯度更通畅、深模型稳定——**当代大模型基本都用Pre-Norm**（GPT-2起）。一句话：原版为了效果，现代为了训得动。

**和其他结构的对照**：vs RNN——并行、长程O(1)、但self-attention是 $O(n^2)$（长序列的代价，后续各种稀疏/线性attention在第4章聊）；vs CNN——CNN局部bias强、数据少时占优，attention数据 hungry但上限高。

## 面试怎么问

- Transformer的整体结构？编码解码各自怎么堆？→ 六六结构+三件套子层，说得出口罩mask的时机
- 为什么需要位置编码？正弦版好在哪？→ 无序性；可区分/连续/相对可表达/可外推
- 多头为什么有效？→ 多子空间多模式，集成
- Decoder的mask是什么？→ 上三角屏蔽，防止看见未来
- Pre-Norm和Post-Norm怎么选？→ 深模型Pre-Norm稳定，原版Post-Norm上限
- 为什么Bert只要编码器、GPT只要解码器？→ 双向理解 vs 自回归生成，结构决定任务（第4章展开）

## 常见坑

- 公式熟但说不清** Decoder训练时mask随步移动、推理时逐步喂入**——训推差异是深问点
- $O(n^2)$ 复杂度这个软肋不知道——长文本的一切优化都从这出发

## 延伸

- 前置：[Attention机制](/vol2-algorithms/ch03-dl/11-attention/)
- 续集（Bert/GPT/位置编码演化/线性attention）：第4章大模型原理
