---
title: Attention 机制
description: 相似度、归一化、加权求和的三步分解——Q/K/V 的检索语义、缩放因子的方差论证、self 与 cross 的区别、三大结构优势的定量账，与推荐系统 target attention 的呼应
---

注意力机制的名字带心理学色彩，本体却是初等代数：**加权平均**。

它的革命性在“权重的来源”——由数据自身的内容动态计算（谁该看谁、看多少），而非卷积的固定邻域或 RNN 的固定递归。

本节以三步分解为骨架（§11.1）、Q/K/V 的检索语义（§11.2）、缩放与多头（§11.3）、self/cross 的区别（§11.4）、三大优势的定量账（§11.5）。

## 11.1 三步分解

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\Big(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}\Big)V.
\tag{11.1}
$$

拆成三步：**(i) 相似度**：$QK^{\mathsf{T}}$ 的每个元素是查询与键的点积（余弦的未归一版）；**(ii) 归一化**：行 softmax 把分数变成和为一的权重；**(iii) 加权求和**：权重对值向量线性组合。

**本质是加权平均**，一切“智能”都藏在第 (i) 步的权重生成里。

图 3-11 的热力图是真实计算的注意力矩阵：行是查询、列是键、格值是权重，“取↔银行”的强关联被模型自动学出（预置的相关向量让该对互相点名）。

![图 3-11 注意力权重矩阵](./assets/attention-heatmap.svg)

## 11.2 Q/K/V 的检索语义

三个投影把一个词向量拆成三种角色：**Q（query）= 我想找什么**；**K（key）= 我可被如何检索**（索引）；**V（value）= 我的实际内容**（载荷）。

检索的物理过程：拿 Q 扫描全表 K，相似度定权重，按权重混合 V，即**软性的可微数据库查询**。

K 与 V 为何要分开（都来自同一输入的两次不同投影）：**匹配空间与载荷空间解耦**：一个词可以被不同问题以不同角度反复检索，而交出的内容保持一套；数学上，两者用不同投影等价于在两个子空间分别建模“索引”与“内容”。

## 11.3 缩放因子与多头

**为什么除以 $\sqrt{d_k}$（方差论证，必考）**：设 $q, k$ 的各分量独立零均值方差 1，则点积 $q^{\mathsf{T}}k$ 的方差为 $d_k$（$d_k{=}64$ 时标准差 8）。分数过大进入 softmax 饱和区，输出近似 one-hot，**梯度消失**（softmax 的雅可比 $\hat p_i(\delta_{ij}-\hat p_j)$ 在 one-hot 处退化）。除以 $\sqrt{d_k}$ 把方差归一回 1，分数保持在 softmax 的线性响应区。**多头机制**：$h$ 组独立的 $(W_i^Q, W_i^K, W_i^V)$ 并行做注意力再拼接（$h{=}8$、每头 $d_k=d/h$ 是标准配置），每个头在**不同子空间**学不同的关注模式（句法头、指代头、位置头……），集成效应；代价是参数与计算按常数因子增加（总维不变时计算量基本持平）。

## 11.4 Self 与 Cross

**Self-attention**：Q、K、V 同源于一个序列，序列自我重写，每个位置综合全序信息后的新表示（Transformer 编码器的发动机；也是 RNN“滚动记忆”的并行替代）。**Cross-attention**：Q 来自序列 A（如解码器当前状态）、K/V 来自序列 B（如编码器输出），做**跨序列的信息搬运**：A 的每个位置按需从 B 里取料（翻译的“对齐”、图文生成的“看图说话”）。两者的判别只看 Q 的来源与 K/V 的来源是否同宗。

## 11.5 三大优势的定量账

**并行**：RNN 第 $t$ 步必须等第 $t-1$ 步，注意力的一次 $QK^{\mathsf{T}}V$ 全序同时算（训练提速一个量级的根源）。**长程直连**：任意两位置的交互路径长度 $O(1)$（RNN 为 $O(T)$、卷积为 $O(\log_T k)$ 感受野累积），长依赖不再靠梯度穿越层层关卡。**参数量**：注意力层的参数在 $d$ 维上是 $O(d^2)$，与序列长度无关（全连接跨位置时是 $O(T^2d^2)$）。代价同样明确：$QK^{\mathsf{T}}$ 对长度 $T$ 呈**平方复杂度**（长文本之战的战场，线性注意力与稀疏化在第 4 卷展开）。**与推荐的呼应**（伏笔）：DIN 把候选物品当 Query 对用户行为序列做 attention，正是本节机制在业务上的化身（第三卷排序篇）。

历史注记：注意力的思想前史比深度学习早半个世纪——核回归（Nadaraya 1964；Watson 1964）以核函数加权的邻居平均做非参数预测，高斯核下的权重正是 softmax 的雏形：d2l 教材以此为注意力的开门讲法（从平均汇聚到核加权再到可学习参数化）。现代机制由 Bahdanau、Cho 与 Bengio（2014）在神经机器翻译中首创。当时编码器把整句压成一个固定向量再解码，长句信息挤在单点里（瓶颈问题的最早表述）；他们的贡献是让解码器每一步“回头看”编码器的全部隐状态并加权取料。三年后 Transformer（Vaswani et al., 2017）把 RNN 骨架整个拆掉、只留注意力与 FFN，标题“Attention is all you need”正是对这段演化线的自白。从“修补 RNN 的配件”到“唯一的引擎”，注意力只用了三年。

## 11.6 数值演算示例

**缩放的手感**。$d_k=64$、两随机向量点积采样：均值 0、标准差 8；两分数相差 16 时，softmax 输出近乎 one-hot（次大项权重降到 $10^{-7}$ 量级）。除以 8 后分数 $\pm2$，分布温和（top 权重约 0.6–0.8），**一行除法救活梯度**。**三步的微型手算**。$Q=(1,0)$、$K_1=(1,0), K_2=(0,1)$、$V_1=(2,0), V_2=(0,3)$、$d_k{=}2$：分数 $(1/\sqrt2,\ 0)\approx(0.71, 0)$ → 权重 $(0.67, 0.33)$ → 输出 $0.67(2,0)+0.33(0,3)=(1.34, 1.0)$，与 K₁ 同向的查询取走 V₁ 的三分之二。**权重的自归一检查**：任意分数整体加常数（每行）不改变输出（softmax 平移不变），这解释了为何缩放因子与温度只改“分布形状”不改“排序”。

## 11.7 小结

注意力=内容自适应的加权平均：QK 定权重、softmax 归一、加权 V；缩放因子治的是高维点积的方差病，多头买的是多视角。

self/cross 的区别（同源与否）决定了它是序列内部的自我重写还是跨序列的搬运。

它的平方复杂度是下一节的软肋，它的并行性是下一节的胜利——两者一起构成 Transformer。

> **面试视角**：“为什么除以 $\sqrt{d_k}$”是注意力的第一必考题：方差论证（点积方差 $d_k$、softmax 饱和即梯度消失）要能当场推。第二梯队：“Q/K/V 为什么分三个投影”（匹配空间与载荷空间解耦）、“multi-head 买什么”（子空间多视角，集成效应）、“self 与 cross 的区别”（Q 与 K/V 是否同宗）。权重矩阵的分析题：“注意力行 softmax 后每行和为一，这个约束意味着什么”（每个查询的配额守恒，输出是值的凸组合）。结合业务的追问即 DIN：候选物料当 Query 对行为序列做 target attention，能把第 (i) 步的相似度对应到“用户历史与候选的相关性”，是推荐算法岗的送分转加分题。

## 参考文献

1. Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017: 5998-6008.
2. Bahdanau D, Cho K, Bengio Y. Neural machine translation by jointly learning to align and translate（注意力的起源）[C]//International Conference on Learning Representations. 2015.
3. Zhou G, Zhu X, Song C, et al. Deep interest network for click-through rate prediction（DIN，业务端注意力的原型）[C]//Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. London: ACM, 2018: 1059-1068.
4. Nadaraya E A. On estimating regression[J]. Theory of Probability & Its Applications, 1964, 9(1): 141-142.
5. Watson G S. Smooth regression analysis[J]. Sankhyā: The Indian Journal of Statistics, Series A, 1964, 26(4): 359-372.
6. Alammar J. The illustrated transformer（可视化经典）[EB/OL]. (2018)[2026-12-22]. https://jalammar.github.io/illustrated-transformer/.
