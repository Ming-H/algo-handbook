---
title: 用户行为序列建模
description: DIN的target attention、DIEN的兴趣进化、SIM的全生命周期长序列
---

# 用户行为序列建模

> 一句话：用户历史行为是最值钱的特征——sum pooling粗暴压缩，DIN拿候选物当query做attention，DIEN加GRU建模兴趣演化，SIM检索式处理超长序列。

## 直觉解释

用户点过100个商品，预测他点不点候选A：把100个行为向量平均掉（pooling）等于把"买过锅"和"看过口红"搅成一锅粥。DIN的洞见：**不同候选该激活不同历史**——候选是口红时，历史里的美妆行为才该被放大。千人千面再进一层：**千物千面**。

## 核心内容

**序列的原始材料**：每个行为的item embedding + 行为时间差（桶化成整数再embedding）+ 行为类型（点击/购买/停留时长加权）。

**三代演化**：

1. **朴素pooling**：sum/average/加权平均——所有候选共享同一个"用户兴趣向量"
2. **DIN（2018，阿里妈妈）**：**候选物当Query对历史序列做attention**，加权求和成"面向该候选的兴趣向量"。附带三件套：GAUC指标（替代全局AUC）、Dice激活函数（自适应PReLU）、Mini-batch Aware正则（大embedding的稀疏正则）
3. **DIEN（2018）**：加**兴趣抽取层**（GRU模拟兴趣迁移）+**兴趣进化层**（AUGRU：attention强度调制GRU更新）——序列的**时序依赖**也管了。代价：GRU串行慢
4. **SIM（2020）**：行为序列长到5万条怎么办——**先检索后精算**：GSU（General Search Unit）从全生命周期行为里快速检索相关子序列，ESU在子序列上做DIN式attention。**长序列的正解是"先筛后聚"不是硬扛**

**实践版的双层attention套路**（不用完整DIEN时）：第一层Multi-Head Self-Attention学序列内部依赖，第二层候选物对序列做target attention——工程和效果的常见平衡点。

**粗排/召回侧怎么办**：没有候选物当query（或太贵）——拿**用户最近一个行为**当query（last-item attention），或离线预训练长期兴趣向量存库。

**行为序列的工程红线**：特征快照必须记录"当时"的序列（离线回溯重建会穿越）；序列长度上限和padding策略影响batch效率。

## 面试怎么问

- DIN的核心思想？解决了pooling什么问题？→ 候选相关的历史加权；平均糊掉了兴趣多样性
- DIEN比DIN多了什么？→ GRU兴趣抽取+演化，时序依赖入模
- 超长序列怎么处理？→ SIM：GSU检索子序列+ESU精算
- 召回侧没有候选怎么做target attention？→ last-item当query或离线预训练
- DIN为什么顺带发明GAUC？→ 全局AUC混入用户间差异（第2章AUC卡的回声）

## 常见坑

- 序列特征离线重建——**穿越重灾区**，必须线上快照
- 把序列建模当"上一个模型"堆上去——序列特征和交叉特征的边际收益要实验排序，不是全都上

## 延伸

- attention原理：[第3章·Attention机制](/vol2-algorithms/ch03-dl/11-attention/)
- RNN基础：[第3章·RNN与LSTM](/vol2-algorithms/ch03-dl/09-rnn-lstm/)
