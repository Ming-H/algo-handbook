---
title: 多任务多目标：ESMM/MMoE/PLE
description: 一个底座出多个塔的三大动机、shared-bottom 的负迁移与跷跷板、MMoE 的软路由、PLE 的专家分家、ESMM 的概率链、损失与打分的融合——精排的第二支柱
---

精排要同时预测点击、转化、时长、互动：**一个模型出多个目标**既是资源问题（一次前向出全套分数）也是数据问题（稀疏目标借稠密目标的梯度）。但多目标有宿敌：

**负迁移**（帮倒忙）与**跷跷板**（A 升 B 降）。本节讲三代结构如何驯服它（图 6-11），以及串行路线的代表 ESMM。

## 11.1 动机与三代结构

**三大动机**：算力（一次前向 vs 多模型）、**数据迁移**（转化的稀疏信号借点击的稠密梯度，即隐式的迁移学习）、终极目标不可直学（CTCVR 样本太少；“没买 ≠ 不喜欢”）。**shared-bottom**（硬共享）：底层全共享 + 各任务独塔。任务相关时互促、**相关性低时负迁移**（数学表述：共享最优解不存在时互相拉扯）。**MMoE**（谷歌 2018）：底座换成 $n$ 个专家网络，**每任务一个门控**（softmax 选专家权重），即软路由：“各自按需取用专家组合”。**PLE**（腾讯，RecSys’20 最佳论文）：MMoE 的专家仍全共享，**PLE 的改法是独占专家 + 共享专家分家**（CTR 专属塔 + CVR 专属塔 + 共享塔，多层堆叠）：任务 k 的输入 = 自己专属专家与共享专家的融合（图 6-11(c)），**共享和独占的边界让模型自己划**。

![图 6-11 多任务三代](./assets/multitask-evo.svg)

## 11.2 ESMM：串行的概率链

与上面并行出多目标不同，ESMM（阿里 2018）解决 CVR 的**样本问题**（第 12 节的主角在此预告）：

$$
\underbrace{pCTCVR}_{\text{全空间可观测}} = \underbrace{pCTR}_{\text{全空间可观测}} \times \underbrace{pCVR}_{\text{点击空间才可观测}}.
\tag{11.1}
$$

训练 $pCTR$ 与 $pCTCVR$（都在曝光空间有监督），CVR 塔作为中间变量被**隐式**导出（乘法联结避免除法爆值）；底层 embedding 共享让点击的稠密信号滋养 CVR。遗留两个病（IEB 固有估偏 + PIP 忽略因果序）交给第 12 节的 ESCM2。

## 11.3 损失与打分的融合

**多 loss 合一**：加权求和 $\sum_k w_k\mathcal{L}_k$。权重是超参也是战场：**量纲失衡**（回归 loss 数值碾压分类）要**动态权重**（随训练轮数变）或**不确定性加权**（UW：让模型自己学 $w_k \propto 1/\sigma_k^2$）。**多分数合一**（排序用）：乘法融合 $\prod_k p_k^{w_k}$ 或加法 $\sum_k w_kp_k$，权重靠线上实验调；**跷跷板的裁决**：主目标（如 CTR）不能掉是原则。稀疏辅助目标（转化）的提升常以主目标微跌为代价，**账要算总收益**（eCPM = CTR × 出价相关量，回到第 1 节的货币）。

## 11.4 数值演算示例

**门控的一步**（MMoE）：CTR 门的 softmax $(0.6, 0.3, 0.1)$、CVR 门 $(0.2, 0.3, 0.5)$：CTR 重用专家 1、CVR 重用专家 3、专家 2 是公共的，**路由矩阵显式化任务的“血缘”**（训练后看门控分布可诊断任务相关性）。**ESMM 的一步**：$pCTR = 0.03$、$pCTCVR = 0.0015$，隐式 $pCVR = 0.05$（点击空间内 5% 转化）；直接训 CVR 若只有 1 万点击样本、ESMM 借 100 万曝光，即**百倍的有效样本杠杆**。**跷跷板的账**：多任务 CTR $-0.1\%$、CVR $+3\%$、出价按转化：eCPM 变动 $\approx -0.1\% + 3\% \times \tfrac{bid_{cvr}\text{ 权重}}{...}$，**总账正即放量**。

## 11.5 小结

多任务的演化 = 驯服“任务打架”的历史：硬共享 → 软路由（MMoE）→ 专家分家（PLE）；串行的 ESMM 用概率链接力样本。融合层（loss 加权与打分加权）是业务立场的最后表达。下一节沿 ESMM 的两个遗留病深入 CVR 预估的纠偏史——因果工具（第 5 卷）在预估模型里的第一次大规模实战。

> **面试视角**：“ESMM 解决什么”：CVR 样本选择偏差，用 CTR 与 CTCR 的概率链接力（全空间样本）。“MMoE 与 hard share 的区别”：软路由，门控按样本分派专家，治跷跷板。“PLE 再进一级”：专家分家（任务私有的与共享的），隔离任务冲突。“融合层是什么”：loss 加权与打分加权是业务立场的最后表达。追问“多任务指标打架怎么上线”：按业务定 Pareto 点，AB 验收。

## 参考文献

1. Ma J, Zhao Z, Yi X, et al. Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts[C]// Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. New York: ACM, 2018: 1930-1939.
2. Tang H, Liu J, Zhao M, et al. Progressive Layered Extraction (PLE): A Novel Multi-Task Learning Model for Personalized Recommendations[C]// Proceedings of the 14th ACM Conference on Recommender Systems. New York: ACM, 2020: 269-278.
3. Ma X, Zhao L, Huang G, et al. Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate[C]// Proceedings of the 41st International ACM SIGIR Conference on Research & Development in Information Retrieval. New York: ACM, 2018: 1137-1140.
4. Kendall A, Gal Y, Cipolla R. Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry[C]// Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE, 2018: 7482-7491.
