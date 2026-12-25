---
title: Transformer
description: 注意力、FFN、残差与归一化的完整装配——编码解码双栈、mask 的训推时序、位置编码的必要性与正弦设计、多头与除根号的回收、Pre/Post-Norm 的当代选择
---

把前四节的零件装配成机器：注意力（第 11 节）负责信息交互、FFN 负责逐位置的非线性变换、残差与 LayerNorm（第 6、8 节）负责深网可训、位置编码补上注意力天生缺失的顺序。

Transformer（2017）以“**注意力 + 逐位置前馈**”两件套替换一切递归——成为大模型时代全部主干的基础。

本节自整体结构起（§12.1），逐件讲清设计动机（§12.2–§12.5），收于 Pre/Post-Norm 与复杂度账（§12.6）。

## 12.1 整体结构：双栈与信息流

编码器栈（6 块）与解码器栈（6 块）的每块结构（图 3-12）：

- **编码块** = 多头 self-attention →（Add & LN）→ FFN →（Add & LN）；
- **解码块** = 带 mask 的 self-attention →（Add & LN）→ **cross-attention**（Q 来自解码器、K/V 来自编码器输出）→（Add & LN）→ FFN →（Add & LN）。

信息流的读法：词嵌入加位置编码后进编码器，产出的**上下文表示矩阵**是解码器 cross-attention 的键值库；解码器自回归地逐词生成：生成第 $t+1$ 词时，masked self-attention 只看已生成的前缀，cross-attention 按需从源语言取料，线性层 + softmax 出下一词分布。

![图 3-12 Transformer 结构示意](./assets/transformer.svg)

## 12.2 Mask：解码器的时序纪律

**因果 mask**（上三角置 $-\infty$）在 softmax 前把“未来位置”的分数压为零概率，解码器的 self-attention 在训练时**并行地**看到整句却只允许每个位置向前看。这带来训推差异的关键：训练时并行算全句（teacher forcing，一次前向出全部位置的 loss）；推理时逐词生成（每步把新词追加进上下文再前向，KV Cache 把已算过的键值缓存以省重复计算，第 4 卷推理篇的入口）。**训练可并行、推理须串行**是自回归生成的本性，mask 是这条纪律的数学化身。

## 12.3 位置编码：补上顺序

self-attention 对输入顺序**天然无感**（置换不变：打乱输入、输出同步打乱，第 11 节的式 (11.1) 中无任何位置项）。顺序信息必须显式注入。原版用**正弦编码**：位置 $pos$、维度 $i$ 的分量取 $\sin/\cos(pos/10000^{2i/d})$。四条设计动机：不同位置编码互异（可区分）；相邻位置平滑（连续性）；

**相对位置可由线性变换表达**（$PE_{pos+k}$ 是 $PE_{pos}$ 的旋转，使模型能学到相对模式）；可外推到训练未见长度（外推实际效果一般，第 4 卷 RoPE 接任的伏笔）。Bert 用

**可学习绝对编码**（位置当词表查表），简单有效但外推为零。

## 12.4 FFN 与两件套的分工

每块的 FFN 是**逐位置**的两层全连接（$d\to4d\to d$，GELU 激活）：**注意力做跨位置的信息搬运，FFN 做各位置内部的非线性加工**，此即“通信与计算分离”的结构哲学。

后续研究（第 4 卷）发现大量知识存在 FFN 权重里（键值记忆假说）。

**残差与 LN 的必要性**是第 3、6、8 节结论的回收：纯注意力堆深同样退化，ResNet 的配方（恒等通道 + 归一化）平移到序列世界。

## 12.5 Pre-Norm 与 Post-Norm

原版把 LN 放在残差**之后**（Post-Norm）：$\mathrm{LN}(x + F(x))$，效果上限高，但深模型训练不稳（梯度要穿过 LN 才到恒等路）。**Pre-Norm** 把 LN 移到子层**之前**：$x + F(\mathrm{LN}(x))$，恒等通道畅通无阻，深模型稳定，代价是理论表达上限略降。**当代大模型默认 Pre-Norm**（GPT-2 起；进一步演化出 RMSNorm，去掉均值中心化只留缩放，第 4 卷）。两式的对照：

**表 3-10　Pre-Norm 与 Post-Norm 对照**

| 维度 | Post-Norm（原版） | Pre-Norm（当代默认） |
|---|---|---|
| 公式 | $\mathrm{LN}(x + F(x))$ | $x + F(\mathrm{LN}(x))$ |
| 恒等通道 | 被 LN 阻断 | 完全畅通（梯度直通） |
| 深模型稳定性 | 差（需 warmup 兜底） | 好 |
| 表达上限 | 略高 | 略低（有“有效深度”折扣） |
| 代表 | 原版 Transformer、BERT | GPT-2 起、当代全部大模型 |

选择口诀：**原版为上限，深模型为稳定**。

## 12.6 复杂度账与小结

每块计算：注意力 $O(T^2 d)$（$T$ 序列长）、FFN $O(Td^2)$，**长序列时平方项主导**（长文本之战的战场）；参数量约 $12d^2$/块（编码块口径；解码块多一组 cross 投影，为 $16d^2$）。

小结：Transformer=注意力（通信）+FFN（计算）+残差与 LN（可训性）+位置编码（顺序）；mask 立起自回归的时序纪律，训推两态（并行训练/串行推理）由此而生。

编码器（双向理解）与解码器（自回归生成）的两分支各自长成 Bert 与 GPT（第 4 卷预训练范式的区别）；而“深预训练 + 残差 + Pre-Norm”的三角组合，正是本卷三大病理章节（梯度、初始化、归一化）的合龙。

原论文的训练配方值得记一笔（工程细节是结构的另一半）：base 模型以 Adam（$\beta_1{=}0.9,\beta_2{=}0.98$）、warmup 4000 步后按步数平方根倒数衰减（Noam 调度，第 14 节谱系的成员）、残差 dropout 0.1、label smoothing 0.1 训练十万步。这套配方里的每件工具都在本章前文出现过，它是第三篇训练实战的预演。

## 12.7 数值演算示例

**参数量账**（$d{=}512$、块数 6）：每块四投影 $(4\times512^2\approx1.05M)$ + FFN $(2\times512\times2048\approx2.10M)$ + LN 忽略 ≈ $3.15M$；编码六块 $\approx18.9M$，解码六块（每块多一组 cross 投影 $\approx1.05M$）$\approx25.2M$；词表 37000 的嵌入与输出投影共用一份权重（原版做法，$\approx18.9M$），合计 $\approx63M$（论文口径 65M，差额在偏置与 LN）。

**mask 的数值**：位置 2 对位置 4 的分数置 $-10^9$，softmax 后权重 $\approx e^{-10^9}/\sum\to0$，**严格不可见**而非“小概率泄漏”。

**位置编码的相似度检查**：$d{=}64$ 时 $PE_0$ 与 $PE_1$ 的余弦约 0.98（相邻平滑），与 $PE_{1000}$ 的余弦降至 0.63、远距各对的余弦在 0.6 上下随距离振荡（远距显著疏远，但并未正交），四条动机的数值体验。

> **面试视角**：Transformer 是深度学习面试的“大题区”。结构级：“画出一个解码块”要含 mask self-attention、cross-attention、FFN 与两处残差归一化；“编码器与解码器的区别”落在双向对自回归、cross-attention 的有无。机制级：“为什么要位置编码”（注意力的置换不变性）、“因果 mask 怎么实现”（上三角 $-\infty$，softmax 后严格为零）、“Pre 与 Post-Norm 怎么选”（表 3-10，深模型为稳定）。复杂度级：“注意力与 FFN 谁在长序列下主导”（$T^2d$ 对 $Td^2$ 的交叉点）、“参数量怎么估”（$12d^2$/块，§12.7 的账）。能报出原论文的参数量（base 65M）与训练配方的候选人凤毛麟角，是拉开差距的储备。

## 参考文献

1. Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017: 5998-6008.
2. Xiong R, Yang Y, He D, et al. On layer normalization in the transformer architecture（Pre/Post-Norm）[C]//Proceedings of the 37th International Conference on Machine Learning. PMLR, 2020, 119: 10524-10533.
3. Su J, Lu Y, Pan S, et al. RoFormer: enhanced transformer with rotary position embedding（RoPE，位置编码的当代演化）[EB/OL]. (2021-04-20)[2026-12-22]. https://arxiv.org/abs/2104.09864.
4. Alammar J. The illustrated transformer[EB/OL]. (2018)[2026-12-22]. https://jalammar.github.io/illustrated-transformer/.
