---
title: 用户行为序列建模
description: 用户历史是最值钱的特征——sum pooling 的糊、DIN 的千物千面、DIEN 的兴趣演化、SIM 的先筛后聚；附召回侧的 last-item 方案与特征快照原则
---

用户历史行为是预估模型里信息量最大的特征族（没有之一）：一个点击序列对“下一个点不点”的预测力远超静态画像。**怎么把变长序列压成固定向量**是这一族特征的核心问题，答案的演化构成推荐模型十年史最精彩的一条线：sum pooling → DIN → DIEN → SIM（图 6-10）。

## 10.1 序列的原料与朴素压缩

每个行为点 = item embedding + 时间差（桶化后 embedding）+ 行为类型（点击/购买/停留加权）。

**朴素 pooling**（sum/average/加权平均）：所有候选共享同一个“用户兴趣向量”；问题不是“压错了”而是“压糊了”：**买过锅的人和看过口红的人**的兴趣被平均进同一个向量，对任何候选都不再锋利。

## 10.2 DIN：千物千面

DIN（Deep Interest Network，阿里妈妈 2018）的洞见一句话：**不同候选应激活不同的历史**。候选是口红时，历史里的美妆行为才该被放大（图 6-10：候选“手机”把手机壳/充电器的历史权重拉到 0.8+，连衣裙/口红压到 0.05）。机制即第 3 卷的 target attention：

$$
\boldsymbol{v}_u(x) = \sum_{j=1}^{L} \alpha_j\, \boldsymbol{h}_j, \qquad \alpha_j = \mathrm{Attn}\big(\boldsymbol{x}_{\text{候选}}, \boldsymbol{h}_j\big),
\tag{10.1}
$$

候选当 Query 对行为序列算注意力、加权求和成“**面向该候选的兴趣向量**”。

DIN 论文附带的三件套值得记住（面试常考）：**GAUC** 指标（第 2 卷第 13 节：全局 AUC 混入用户间差异，DIN 为此而设）、**Dice 激活函数**（自适应 PReLU）、**Mini-batch Aware 正则**（大 embedding 矩阵的稀疏更新正则）。

![图 6-10 DIN 的 target attention](./assets/din-attention.svg)

## 10.3 DIEN 与 SIM：时序与长度

**DIEN**（2018）：DIN 的加权是无序的。序列的**时序依赖**（兴趣怎么迁移）没被建模。DIEN 加两层：兴趣抽取层（GRU 模拟迁移）+ 兴趣进化层（AUGRU：注意力强度调制 GRU 更新）。代价：GRU 串行慢。**SIM**（2019）：行为序列长到五万条（全生命周期）怎么办？**先筛后聚**：GSU（General Search）从全量行为里**检索**出与候选相关的子序列、ESU 在子序列上做 DIN 式 attention；长序列的正解是“先筛后聚”不是硬扛（检索思想的内嵌）。

**召回/粗排侧的妥协**：没有候选物当 Query（或代价太高）：用**用户最近一个行为**当 Query（last-item attention）或离线预训练长期兴趣向量存库（第 6 节双塔的行为序列处理即此类）。

## 10.4 工程原则与数值演算

**特征快照原则**：序列特征必须记录“**当时**看到的序列”：离线回溯重建会穿越（第 2 卷第 20 节清单第 1 条的序列版：回溯会把“后来才发生的行为”混进“当时的兴趣”）。**数值演算**：候选 $\boldsymbol{x}$、历史 $\{\boldsymbol{h}_j\}$、点积分数 $(3.2, 1.1, 0.3, 2.8)$ → softmax 权重 $(0.42, 0.05, 0.02, 0.28)$（温度 1）：**前两名吃掉七成权重**，兴趣向量高度面向当前候选；换候选后分数重排、权重重分配，即千物千面的数值形态。**sum pooling 对照**：等权 $0.25\times4$：四段历史平均进一个向量，候选换什么都不变。**SIM 的检索账**：五万条序列、GSU（内积粗筛到 50 条）+ ESU（50 条的 attention），计算量从 $5万\times d$ 降到 $5万$（粗筛，可用索引） + $50\times d$，是**两三个数量级的削减**。

## 10.5 小结

序列建模的演化线浓缩为一句话：**从“糊成一锅”到“按需激活”到“尊重时序”到“先筛后聚”**——每一步都在解决上一步的天花板。它与多任务模型（下一节）是精排的两大支柱：序列给模型“记忆”，多任务给模型“多目标”。

> **面试视角**：序列建模的主线题“从平均池化到 DIN 到 SIM 演化了什么”：糊成一锅到按需激活（target attention）到先筛后聚（长序列检索），每步解决上一步的天花板。“DIN 的核心”答候选物料当 Query 对行为序列做注意力（第 3 章第 11 节的业务化身）。“为什么要 SIM”：行为序列长到万级后注意力算不动，两级检索先召回相关行为。时序信息（DIEN/BST 线）作为进阶一句带过。

## 参考文献

1. Zhou G, Zhu X, Song C, et al. Deep Interest Network for Click-Through Rate Prediction[C]// Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. New York: ACM, 2018: 1059-1068.
2. Zhou G, Mou N, Fan Y, et al. Deep Interest Evolution Network for Click-Through Rate Prediction[C]// Proceedings of the AAAI Conference on Artificial Intelligence. Palo Alto: AAAI Press, 2019, 33(1): 5941-5948.
3. Pi Q, Bian W, Zhou G, et al. Practice on Long Sequential User Behavior Modeling for Click-Through Rate Prediction[C]// Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. New York: ACM, 2019: 2671-2679.
4. 王喆. 深度学习推荐系统[M]. 北京: 电子工业出版社, 2020.
