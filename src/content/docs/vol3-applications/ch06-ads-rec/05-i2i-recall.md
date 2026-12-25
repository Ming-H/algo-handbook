---
title: i2i 召回：从词向量到 Graph Embedding
description: 行为共现学物料相似度：Item2Vec 的平移、DeepWalk 的图游走、Node2Vec 的同质/结构双倾向、EGES 的属性兜底，与 Airbnb 的 Hard Negative；第 2 卷 Embedding 思想的召回实战
---

第 2 卷第 10 节建立了 Embedding 的思想（word2vec 三部曲）；本节把它**平移到物料世界**：把用户行为序列当句子、物料当词，共现关系压进向量：序列直学是 Item2Vec，建图游走是 DeepWalk 系，带属性兜底是 EGES。

i2i 召回是多路里的“共现路”主力，也是冷启动与可解释性的重要来源。

## 5.1 Item2Vec：序列直学

用户行为序列当句子、滑窗内的物料互为正样本、全库随机负采样、NEG loss，word2vec 原样照搬（第 2 卷第 10 节的式 (10.1)–(10.2) 的物料版）。

简单、无需模型基础设施；**原始痛点**：冷启动物料无行为、无向量。

**i2i 的正负样本**：正 = 同 session 滑窗内共现；负 = 全库随机（第 7 节分布匹配在此同样适用）；**Airbnb 的进阶**：预订成功的房源与点击过的房源也成正样本（转化信号加权进共现）；同城房源作 Hard Negative（“太像了”的负例逼模型学细粒度差异，第 6 节第 4 层策略的工业原型）。

## 5.2 DeepWalk：图上游走

行为序列先聚合成**物料关系图**（共现次数当边权），再随机游走生成新序列、序列喂 word2vec，**跨 session、跨用户的二阶以上共现**被游走路径捕捉（A-B 共现、B-C 共现 → 游走出 A-C 路径，直学的序列里没有这条边）。跳转概率 = 边权/出边权重和。**Node2Vec**：游走的两种倾向用 $p/q$ 两参数调配：

**同质性**（DFS：相邻物料相似，“常一起被买”）、

**结构性**（BFS：结构位置相似的物料相似，如“入口款/长尾款”的角色相似）。

**EGES**（阿里）：冷启动物料无行为，用**属性向量加权融合兜底**：总向量 = ID 向量与各属性（类目/品牌/价格带）向量的指数加权平均、权重可学（指数避免零权重 + 梯度性质好）。**行为不够属性凑**，是 Embedding 冷启动的通用思路。

## 5.3 GNN 续集与选型

GCN/GraphSAGE 把“游走 + w2v”升级为“消息传递”学节点表征。

GraphSAGE 是**归纳式**的（学转化函数而非直接学向量，新节点代入特征即得向量，第 2 卷第 11 节家族表）；PinSage 把它工程化（邻居采样 + MapReduce 分布式推理）。

**选型速查**：无图基础设施起步 → Item2Vec；跨 session 共现重要 → DeepWalk/Node2Vec；冷启动严重、属性完备 → EGES；图规模大且要归纳 → GraphSAGE 系。

## 5.4 数值演算示例

**共现到相似度的传导**：物料 A、B 在 100 个 session 中共现、B、C 共现 60 次，直学的序列里 A-C 相似度仅由“恰好同窗”决定（可能近零）；建图后游走 A→B→C 的路径概率 $\propto w_{AB}\times w_{BC}$，**二阶共现显式进入向量**。**EGES 权重的一步**：某物料的 ID 向量与类目向量的学得权重 $(0.6, 0.4)$，总向量偏向个体行为；新物料无 ID 向量（正则把它的 ID 权重压到 0），退化为纯属性向量，**冷启动的软着陆**。**Hard Negative 的收益账**（Airbnb 论文口径）：同城负例混入 20% 后，“同城市不同街区”的区分度（held-out 预订的召回率）显著提升，**难的负例教会模型看细节**。

## 5.5 小结

i2i 召回是 word2vec 思想的物料转世：序列直学（Item2Vec）→ 图游走（DeepWalk/Node2Vec）→ 属性兜底（EGES）→ 消息传递（GraphSAGE），每步解决上一步的覆盖缺口。它管共现与相似，u2i 双塔管语义与个性化——两路互补构成向量召回的主力。下一节进入双塔本尊。

> **面试视角**：“Item2Vec 与 word2vec 什么关系”：词换物料、共现窗口换同 session 消费，数学原封不动（第 3 章第 10 节的直系后代）。“DeepWalk 与 Node2Vec 的区别”：随机游走采样节点序列再跑 Skip-gram，后者以 p/q 参数调节深度与广度的偏好。“EGES 解决什么”：冷启动物料无行为，用属性边兜底。“i2i 与双塔怎么分工”：共现相似对语义个性化，两路互补。

## 参考文献

1. Barkan O, Koenigstein N. Item2vec: neural item embedding for collaborative filtering[C]//Proceedings of the 2016 IEEE 26th International Workshop on Machine Learning for Signal Processing (MLSP). Vietri sul Mare: IEEE, 2016: 1-6.
2. Perozzi A, Al-Rfou R, Skiena S. DeepWalk: online learning of social representations[C]//Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2014: 701-710.
3. Grover A, Leskovec J. node2vec: scalable feature learning for networks[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2016: 855-864.
4. Wang J, Huang P, Zhao H, et al. Billion-scale commodity embedding for e-commerce recommendation in Alibaba[C]//Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2018: 839-848.
5. Grbovic M, Cheng H. Real-time personalization using embeddings for search ranking at Airbnb[C]//Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2018: 311-320.
