---
title: 位置编码演化
description: 从正弦、可学习到 RoPE 的三代演化——相对性从旋转差而来的数学、长度外推的插值家族（PI/NTK/YaRN）、ALiBi 的线性偏置备选、lost in the middle 的外推代价——顺序信息的注入史
---

第 3 章第 11 节立过账：self-attention 对输入顺序**置换不变**，打乱输入输出同步打乱。顺序信息必须显式注入，注入方式的演化构成一条主线：**绝对编码（正弦/可学习）→ 相对编码 → 旋转编码（RoPE）**，每一代都在回答同一个问题的更严格版本：位置信息怎么放进去，才既表达相对距离、又撑得住没见过的长度。

## 4.1 三代演化

**第一代：正弦编码（原版 Transformer，2017）**。位置 $pos$、维度 $i$ 的分量取 $\sin/\cos(pos/10000^{2i/d})$，与词向量相加后进网络。四条设计动机（可区分、平滑、相对位置可线性表出、理论可外推）在第 3 章第 12 节已过；实务的教训是**实际外推一般**：训练没见过的长度上注意力分布迅速失真。

**第二代：可学习绝对编码（GPT-2/Bert）**。位置当词表查表学。简单有效，但训多长就只能用多长，**外推为零**：这是它的结构性天花板，也是后续演化的直接动机。

**第三代：RoPE 旋转位置编码（Su et al., 2021，现代主流）**。把 $q$、$k$ 向量的每两维当成一个复数，按**所在位置**旋转角度后再做点积。机制的数学核心值得展开：设位置 $m$ 的查询向量经旋转 $\theta_m$、位置 $n$ 的键向量经旋转 $\theta_n$，点积中的相位项相乘即 $e^{i(\theta_m-\theta_n)}$。**旋转角相减，绝对位置消去，点积只依赖相对位置差 $m-n$**。相对性不是学出来的，是构造出来的。

## 4.2 RoPE 为什么赢与外推家族

**赢的三条理由**。其一，相对位置天然表达：绝对编码要模型自己从两个向量“猜出”相对关系，RoPE 直接把相对差写进注意力分数。其二，与注意力机制零冲突：不改架构、不加参数，只在 $qk^{\mathsf{T}}$ 前各做一次逐维旋转。其三，**外推可操作**：旋转的基频 $10000$ 是可调的旋钮，一族插值技巧由此生长。

**外推家族**（4K 训练扩到 16K+ 不重训的底座）：

- **位置插值（PI）**：把位置 $m$ 缩放为 $mL'/L$（目标长度对训练长度），旋转角变小、远位置被压回已见区间；原论文以千步级微调把 Llama 33B 扩四倍到 16K 找回质量。
- **NTK-aware scaling**：不改位置、改**基频**（$10000\to$ 更大），等效于对高频少插值、低频多插值，零样本外推的效果更好。
- **YaRN**：分段插值加注意力温度补偿，比朴素插值省十倍微调 token，把 Llama-2 系扩到 128K 仍可外推，是“128K 上下文”宣传的技术底座。

**ALiBi 备选**（Press et al., 2021，BLOOM 采用）：不编码，直接给注意力分数加**线性距离惩罚**（$-c\cdot|m-n|$，每头一个斜率 $c$）。极简、短训长测的外推好，但表达力弱于 RoPE，当代主干少用。

## 4.3 外推不是免费的：lost in the middle

窗口数字扩大不等于长文本用好。信息放在上下文中部时，模型的检索准确率呈**两头高中间低的 U 形**（Liu et al., 2024）：开头（预训练分布内位置）与结尾（近因）被优先利用，中部被“略读”。工程对策：重要信息放开头结尾、RAG 分块检索替代整段塞入（第 8 章）、评测看 needle-in-haystack 而不只看窗口标称值。**外推的代价藏在质量里，不在长度数字里。**

## 4.4 数值演算示例

**旋转的一步**（二维情形）。设 $q=(1,0)$、$k=(1,0)$（同向），位置 $m=3$、$n=1$，旋转角按 $\theta_j = m/10000^{2j/d}$ 简化为每单位位置 $0.1$ 弧度。$q$ 旋转 $0.3$、$k$ 旋转 $0.1$：点积 $= \cos(0.3-0.1) = \cos 0.2 \approx 0.980$。把两个位置同时平移十步（$m=13,n=11$）：差仍是 $0.2$，点积不变，这是**平移不变性的直接验证**，绝对位置在点积中消去。对照：换 $k$ 到位置 $n=31$（差 $-2.8$ 弧度）：$\cos(-2.8)\approx-0.94$，注意力分数随距离振荡衰减，这正是 RoPE 隐含的“远距离自动降温”。

**插值的账**：4K 训练、目标 16K：PI 把位置 $16000$ 压回 $16000/4=4000$（已见区间），旋转角缩小四倍；NTK 改基频 $10000\to$ 约 $2.4\times10^7$（按 $10000^{4}$ 量级），高频维度几乎不缩、低频维度大缩，**两种缩法在频谱上的分工**是它们效果差异的来源。

**lost in the middle 的数值**（第 5 节将复用的数据）：针放位置 1/64/128 的检出率 $(95\%, 71\%, 88\%)$：U 形；信息前置或后置后 $(95\%, 88\%, 93\%)$：位置策略的免费收益。

## 4.5 小结

位置编码从绝对走向相对：正弦编码首创显式注入但外推一般，可学习绝对编码简单但零外推，RoPE 以“旋转角相减”把相对性构造进注意力分数、以外推家族撑起长上下文，ALiBi 用线性偏置换取近乎免费的外推。选型口径：当代主干默认 RoPE（配 NTK/YaRN 外推），短文本场景随意。位置解决“怎么表达顺序”，长度的另两关（注意力平方复杂度与缓存账）在下一节。

> **面试视角**：三连问的动线。第一问“为什么需要位置编码”：注意力的置换不变性（第 3 章第 11 节的式 (11.1) 里没有任何位置项）。第二问“RoPE 的核心思想”：$qk$ 按位置旋转后点积，**旋转角相减使绝对位置消去**，能说出这一步的候选人不多，是考点本体。第三问“上下文怎么扩”：位置插值/NTK/YaRN 的谱系，答“改旋转基频不重训”。加分的反向认知是外推的代价：lost in the middle 的 U 形曲线说明窗口数字不等于检索质量。

## 参考文献

1. Su J, Lu Y, Pan S, et al. RoFormer: enhanced transformer with rotary position embedding[EB/OL]. (2021-04-20)[2026-12-22]. https://arxiv.org/abs/2104.09864.
2. Press O, Smith N, Lewis M. Train short, test long: attention with linear biases enables input length extrapolation（ALiBi）[EB/OL]. (2021-08-28)[2026-12-22]. https://arxiv.org/abs/2108.12409.
3. Chen S, Li B, Shao N, et al. Extending context window of large language models via position interpolation[EB/OL]. (2023-06-27)[2026-12-25]. https://arxiv.org/abs/2306.15595.
4. Peng B, Quesnelle J, Wu H, et al. YaRN: efficient context window extension of large language models[EB/OL]. (2023-09-01)[2026-12-25]. https://arxiv.org/abs/2309.00071.
5. Liu N F, Lin K, Hewitt J, et al. Lost in the middle: how language models use long contexts[J]. Transactions of the Association for Computational Linguistics, 2024, 12: 157-173.
6. Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017: 5998-6008.
