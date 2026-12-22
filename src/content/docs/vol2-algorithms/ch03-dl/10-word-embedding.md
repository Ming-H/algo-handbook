---
title: 词向量三部曲
description: Embedding 概念的源头——分布式假设与 Skip-gram/CBOW、负采样与层次 softmax 的效率设计、GloVe 的计数路线、FastText 的子词泛化、ELMo 的动态突破，与推荐系统 Item2Vec 的平移
---

“一个词的含义由它的上下文决定”（分布式假设）。把这个语言学直觉变成可计算的对象，是 representation learning 的开山故事。本节讲透三部曲：word2vec 把共现统计压进向量（§10.1–§10.3）、GloVe 换全局计数的路线（§10.4）、ELMo 让向量随语境流动（§10.5）。它的地位远超 NLP 本身：第三卷召回篇的 Item2Vec、双塔的用户/物料向量、FM 的隐向量——**“Embedding”这个全书高频词的源头在此**。

## 10.1 word2vec：两种姿势一个本质

**Skip-gram**：中心词预测上下文（“公园”预测 ±2 窗口内的词）；**CBOW**：上下文预测中心词。图 3-10(a) 给出窗口示意。模型本体朴素到令人意外：**没有隐层激活的浅网络**，即词表查表 + 线性输出层，训练完要的**不是模型而是权重**（查表矩阵即词向量）。这一定位要讲清：word2vec 是“借预测任务的壳、行共现统计降维之实”：它不解语言，只把“经常出现在类似上下文”压成“向量相近”（图 3-10(b) 的语义算术即其线性结构的产品）。

$$
\max_\theta \sum_{t}\sum_{-c\le j\le c,\, j\ne 0}\ \ln P(w_{t+j}\mid w_t;\theta), \qquad P(o\mid c) = \frac{\exp(\boldsymbol{v}_o^{\mathsf{T}}\boldsymbol{v}_c)}{\sum_{w\in V}\exp(\boldsymbol{v}_w^{\mathsf{T}}\boldsymbol{v}_c)}.
\tag{10.1}
$$

分母对全词表的求和是训练急剧增长点，引出效率两件套（§10.2）。**选型**：大语料/稀疏高频词场景 Skip-gram 占优（工业默认），小语料快速训练用 CBOW。

![图 3-10 word2vec 的窗口与线性结构](./assets/word2vec.svg)

## 10.2 负采样与层次 softmax

**负采样**（Negative Sampling）把式 (10.1) 的 $|V|$ 类 softmax 改写为**二分类**：正例（真共现对）+ $k$ 个负例（按频率加权的随机词，$k\approx5$–20）：

$$
\ln\sigma(\boldsymbol{v}_o^{\mathsf{T}}\boldsymbol{v}_c) + \sum_{i=1}^{k}\mathbb{E}_{w_i\sim P_n}\Big[\ln\sigma(-\boldsymbol{v}_{w_i}^{\mathsf{T}}\boldsymbol{v}_c)\Big],
\tag{10.2}
$$

每步只更新 $1+k$ 个词的向量，其余 $|V|-1-k$ 个原地不动，**把全表 softmax 的 $O(|V|)$ 每步成本压到 $O(k)$**。负例分布取

**频率的 3/4 次幂**（$P_n(w)\propto \mathrm{count}(w)^{0.75}$），压低超高频词、保住中频词的信息量。**层次 softmax** 把输出层组织成二叉树（按词频构造的霍夫曼树），路径长度 $\log|V|$，每词只更新路径上的节点；完全二叉树同为 $O(\log|V|)$，霍夫曼让

**高频词走短路径**（更新更少）。两条效率路线是深度学习“负采样近似 softmax”思想的首次大规模演练（第三卷召回的 sampled softmax 是其直系后代）。

## 10.3 GloVe：全局计数的路线

word2vec 逐窗口滑（局部预测），GloVe 直接对**全局共现矩阵**分解：构造词-词共现计数 $X_{ij}$，拟合

$$
\min_{\theta}\sum_{i,j} f(X_{ij})\big(\boldsymbol{v}_i^{\mathsf{T}}\tilde{\boldsymbol{v}}_j + b_i + \tilde b_j - \ln X_{ij}\big)^2,
\tag{10.3}
$$

权重函数 $f$ 压制超高频共现对（$f(X)=\min(1,(X/X_{\max})^{3/4})$ 一类）。

**对照**：局部预测 vs 全局计数；GloVe 的矩阵分解天然可并行、大语料训练快；效果上两者长期互有胜负（语义类推 Skip-gram 略胜、相关度任务 GloVe 略胜），工程按数据规模与管线习惯选。

## 10.4 FastText：子词泛化

FastText 把词拆成**字符 n-gram**（“where” → “wh, whe, her, ...”）求和表示，两个收益：**未登录词（OOV）天然有向量**（拼写变体、错误拼写由子词拼出）；形态丰富语言（德语、芬兰语）的泛化更强。代价是向量数与计算量按子词数膨胀。工业定位：文本分类的快枪手、冷启动场景的兜底向量。

## 10.5 ELMo：从静态到动态

静态向量一词一向（“苹果”在果汁与手机语境同脸）。ELMo 以**深双向 LSTM 语言模型**为骨干：预训练“看上下文预测当前词”，取各层隐状态的加权组合为词向量，

**上下文相关**（同一个“苹果”两副面孔）。这一步是“预训练语言模型”范式的起点：GPT/BERT 把骨干换成 Transformer（第 12 节与第 4 卷），故事在此交接。ELMo 的“层加权”还预告了后文的通用现象：

**不同层携带不同粒度的信息**（浅层句法、深层语义），下游加权选择。

## 10.6 数值演算示例

**负采样的更新账**。词表 10 万、$k=5$：每步更新 $1+1+5=7$ 个向量（中心、正例、负例）对 $2\times7$ 个参数块，全表 softmax 则是 10 万；**速度比约 $10^4$ 量级**。**频率 3/4 次幂**：两词计数 $10^6$ 与 $10^3$，原始比 $1000{:}1$，采样比 $10^{4.5}{:}10^{2.25}\approx178{:}1$，高频压制约 5.6 倍。**语义算术验证**（图 3-10(b) 的构造规则）：设性别方向 $\boldsymbol{g}=\boldsymbol{v}_{man}-\boldsymbol{v}_{woman}$，则 $|\boldsymbol{v}_{king}-\boldsymbol{g}-\boldsymbol{v}_{queen}|\approx0$ 而 $|\boldsymbol{v}_{king}-\boldsymbol{g}-\boldsymbol{v}_{apple}|\gg0$，**关系=向量平移**只在训练充分、语义密集的子空间成立。

## 10.7 小结

三部曲的每一步都在回答“表示从哪来”：共现统计（w2v 的窗口）、全局计数（GloVe 的矩阵）、语境流动（ELMo 的双向 LM）。

效率设计（负采样、树 softmax）与子词泛化（FastText）是工程侧的两笔遗产。

向第三卷的平移一句话立好：把“词”换成“物品”，共现=同 session 消费、Skip-gram=Item2Vec、负采样=召回的负例策略，**同一数学，两片战场**。

## 参考文献

1. Mikolov T, Chen K, Corrado G, et al. Efficient estimation of word representations in vector space（word2vec）[C]//International Conference on Learning Representations. 2013.
2. Mikolov T, Sutskever I, Chen K, et al. Distributed representations of words and phrases and their compositionality（负采样）[C]//Advances in Neural Information Processing Systems 26. Lake Tahoe: Curran Associates, 2013: 3111-3119.
3. Pennington J, Socher R, Manning C. GloVe: global vectors for word representation[C]//Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing. Doha: ACL, 2014: 1532-1543.
4. Bojanowski P, Grave E, Joulin A, et al. Enriching word vectors with subword information（FastText）[J]. Transactions of the Association for Computational Linguistics, 2017, 5: 135-146.
5. Peters M E, Neumann M, Iyyer M, et al. Deep contextualized word representations（ELMo）[C]//Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics. New Orleans: ACL, 2018: 2227-2237.
