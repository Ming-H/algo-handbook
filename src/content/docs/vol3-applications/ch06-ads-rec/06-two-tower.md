---
title: 双塔 DSSM 召回
description: 解耦换速度的 u2i 主力：两塔结构与检索流程、正负样本的四层策略（batch 负采样/混合/logQ 修正/业务 Hard 负例）、温度与 L2 的对比学习技巧、Sampled Softmax 家族；召回的标准件
---

多路召回的**主召回**（权重最大的一路）通常向量化：用户与物料各自成向量，线上只算一次用户向量去物料向量库检索近邻（图 6-6）。**双塔架构**因此成为工业标准件，它的全部设计围绕一个约束：**线上只有一次用户侧计算的机会**。

## 6.1 结构与检索

用户塔（画像 + 行为序列 → embedding + MLP）与物料塔（ID/内容特征 → embedding + MLP）**各自独立**、输出同维向量；匹配层为内积或余弦（图 6-6 绿色框的 ANN 检索）。

部署形态是解耦的兑现：**物料向量离线批量算好灌库**（Faiss/HNSW，第 8 节），用户向量线上实时算：两塔到最后一刻才“见面”（一次内积），这就是快的原因。

**为什么必须解耦**（第 4 节多路召回的重申与深化）：精排鼓励交叉（用户 × 物料全交互），召回面对百万候选**无法两两交互**：特征不能用交叉特征、模型不能把两侧拼一起喂 DNN。解耦不是设计偏好，是复杂度的物理约束：交叉计算 $O(N_{\text{候选}}\times d)$ 变成一次用户向量 + ANN 的 $O(\log N)$。

![图 6-6 双塔召回](./assets/two-tower.svg)

## 6.2 正负样本

**正样本**：真实交互过的 item（u2i）；同 session 交互过的两个 item（i2i 孪生版）；用户两半行为历史互为正例（u2u 孪生版，自监督的味道）。**负样本的四层策略**（召回的胜负手，分布对照见第 7 节的图 6-7）：

1. **Batch 内负采样**：batch 里其他样本的正例当负例，零成本，但负例全是热门（Hard 偏多）+ 偶发假负例（同 batch 撞正例）；
2. **混合负采样**：batch 内（Hard）+ 全库随机缓存（Easy）按比例混，难度光谱铺开；
3. **logQ 热门修正**：热门 item 更易被采成负例，loss 按采样概率修正（$\log Q_j$ 项，把“采样偏差”从对比目标中扣除）；
4. **业务 Hard 负例**：同城/同类目/被拒绝等“太像了”的负例，加大学习难度（难例挖掘在召回侧的化身）。

## 6.3 三个对比学习技巧

**L2 归一化**：两塔输出除以自身范数再内积 = 余弦，训练稳、检索空间规整（向量球面上操作）。**温度系数** $\tau$：内积除以 $\tau$ 再 softmax：

$$
\mathcal{L} = -\log\frac{\exp(\langle u, v^+\rangle/\tau)}{\exp(\langle u, v^+\rangle/\tau) + \sum_j\exp(\langle u, v^-\_j\rangle/\tau)}.
\tag{6.1}
$$

$\tau$ 小 → 错误惩罚指数放大（精准记忆型，推荐头部集中）；$\tau$ 大 → 宽容（泛化探索型，多样性），是**精度与多样性的旋钮**（第 3 卷第 13 节温度的召回版）。

**大 batch 红利**：batch 越大负例越多、对比越充分（in-batch softmax 的规模化收益，十倍 batch 常换来可测的召回率提升）。

## 6.4 损失函数与天花板

召回只关心相对序，不用 point-wise 的 logloss：

**NCE / Sampled Softmax**（近似全库 softmax，与第 2 卷第 10 节词向量的负采样同源同构，word2vec 的推荐转世）/

**Pairwise**（正例分数高于负例一个 margin）。**天花板**：两塔晚交互，精细的特征交叉做不了（这正是精排的价值），双塔召回 + 精排交叉是互补组合而非竞争。

## 6.5 数值演算示例

**温度的手感**：正例内积 0.8、负例 $(0.5, 0.2)$，按式 (6.1) 做三候选 softmax。$\tau = 0.1$：logit $(8, 5, 2)$，概率 $(0.950, 0.047, 0.002)$；$\tau = 0.05$：logit $(16, 10, 4)$，概率 $(0.997, 0.0025, 6\times10^{-6})$——**温度减半，落在负例上的概率质量缩小约 20 倍**（精确记忆 vs 宽容泛化的数值形态）。**L2 的一步**：两向量 $(3, 4)$ 与 $(4, 3)$：裸内积 $24$；归一化后 $\cos = 24/25 = 0.96$。归一化把“模长红利”抹掉，**只比方向**（防止某些物料靠大模长霸屏）。**logQ 修正的账**：物料 $A$ 被采为负例的概率是 $B$ 的 10 倍，不加修正时 $A$ 的向量被推离全体的力度是 $B$ 的 10 倍（热门过度惩罚）；修正后两者等效（按 $\log Q$ 扣除采样偏差）。

## 6.6 小结

双塔以解耦换速度（一次用户向量 + ANN）、以四层负样本配难度光谱、以温度与 L2 调对比的几何，这就是它成为“召回标准件”的全部原因。下一节把负样本的故事从双塔扩展到全系统（召回与排序的负例为何必须不同），再下一节进入 ANN 的算法账本。

> **面试视角**：“双塔为什么快”：用户塔离线算一次、物料塔建索引，在线只做一次 ANN 检索，结构与速度的兑换。“负样本为什么不能只用曝光未点击”：难度光谱错位，四层负例（batch 内随机、热门、难负例、曝光未点击）各配一段难度。“温度与 L2 归一化调什么”：对比学习的几何，温度控制分布尖锐度、归一化把内积变余弦。“双塔的天花板在哪”：两塔无交互，交叉特征进不来，这是它守召回不进精排的原因。

## 参考文献

1. Huang P S, He X, Gao J, et al. Learning deep structured semantic models for web search using clickthrough data[C]//Proceedings of the 22nd ACM International Conference on Information & Knowledge Management. New York: ACM, 2013: 2333-2338.
2. Yi X, Yang J, Hong L, et al. Sampling-bias-corrected neural modeling for large corpus item recommendations[C]//Proceedings of the 13th ACM Conference on Recommender Systems. New York: ACM, 2019: 269-277.
3. Radford A, Kim J W, Hallacy C, et al. Learning transferable visual models from natural language supervision[C]//Proceedings of the 38th International Conference on Machine Learning. PMLR, 2021: 8748-8763.
4. 王喆. 深度学习推荐系统[M]. 北京: 电子工业出版社, 2020: 第 6 章.
