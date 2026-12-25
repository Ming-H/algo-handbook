---
title: AUUC 与 Qini
description: 无真值的评估困局与排序自洽解——十分位柱状到 uplift/Qini 曲线的推导、两条归一化的差别、Qini 的三个缺陷、线上三臂验证的终审设计——CATE 模型的考卷
---

分类模型有真 label 可以对答案；uplift 模型的“真增量”是反事实——**永远缺席**。评估的出路：在**随机实验数据**上考“排序的自洽”：模型说增量最高的人，真实桶增量真的最高吗？本节自浅入深推完这套考卷（图 5-13 的真实模拟贯穿）。

## 13.1 从柱状图到曲线

**十分位柱状图**：按模型分数降序切十分位，每桶内算（处理组转化率 − 对照组转化率），直观看“头部浓度”；但模型间难比（两根柱子各有高低说不出总账）。**累积曲线族**依次补上总量维度：

**Cumulative Uplift 曲线**：top-$k$ 比例内的增量随 $k$ 变化，看头部浓度；**Cumulative Gain 曲线**：top-$k$ 内的**增量绝对量**（乘上人数），即策略真正能收获的量，**峰值即最优投放比例**（峰值后再投放是在给负增量人群花钱）。**Uplift 曲线与 AUUC**：$f(k) = $ top-$k$ 的累积增量量，对随机线（斜线）取面积差、归一化即 AUUC。**Qini 曲线与 Qini 系数**：uplift 曲线在两组样本量不等时有系统偏差。把增量**缩放到处理组规模**上再累积（消组间比例失衡），归一化面积即 Qini 系数，**失衡场景比 AUUC 稳**。图 5-13 并绘三线：完美排序（真 CATE）拱最高、模型排序（带噪声）次之、随机排序贴基线。**拱起的面积就是模型的全部价值**。

![图 5-13 Uplift 曲线族（真实模拟）](./assets/uplift-curves.svg)

## 13.2 Qini 的三个缺陷与读图纪律

**一，头部不敏感**：Qini 是全曲线积分，头部排序烂而中后段好也能拿高分。**预算场景头部才值钱**（前 10% 的人群分配决定 ROI），对策是头部加权的 Qini 或直接报 top-decile 柱状。**二，排序准 ≠ 校准准**：Qini 只考序，绝对值歪了（所有 CATE 翻倍）Qini 不动；**要绝对值的下游（计费、预算求解）必须另查校准**（预测 CATE 分桶 vs 实测桶增量的校准曲线，第 6 卷 PCOC 的 uplift 版）。**三，评估人群 ≠ 全人群**：被评的常是实验用户而非全体，不同投放策略下预算消耗不可比。快手 LBCF 为此提出“平均增益百分比”口径。**读图纪律**：图上永远画三条线（模型 / 随机 / 理论最优）。模型线离随机线的高度是“比瞎投好多少”，离最优线的距离是“还差多少”。

## 13.3 铁律与三臂终审

**数据铁律**：评估必须在**随机实验数据**上。观察数据上的 Qini 混着选择偏差，曲线漂亮得像免费午餐、上线原形毕露；理想配置再留一撮**从未投放的随机 holdout** 当“永远不干预”的基准锚。**线上终审（三臂设计）**：离线 Qini 只是初筛，最终以三臂随机实验定生死：A 臂“按模型分投放”（头部人群）、B 臂“随机等量投放”、C 臂“不投放”。**A vs B 的增量差是排序价值、A vs C 是投放总增量**；终审指标是**增量 ROI**（第 14 节的账本）。

## 13.4 数值演算示例

**五分位手算**：随机实验、每组各 200 人，按模型分数排序，各桶增量 $=(+0.08, +0.04, +0.01, -0.02, -0.04)$。**十分位柱状的读法**：单调递减的柱，排序自洽；第三桶后转负，**投放应止步于 60%**。**Qini 的一步**：top-20% 的累积增益（缩放后）$= 0.08\times40 = 3.2$（单位：增量人次数）；top-40% $= (0.08+0.04)\times80 = 9.6$；随机线在同点位 $=\bar\tau\times k$（$\bar\tau = 0.014$）。曲线-随机线的面积差即 Qini 分子。**缺陷一的数值体验**：把前两桶的排序对调（$0.04, 0.08, \dots$）。总 Qini 几乎不变（积分守恒），但 top-20% 的投放收益从 $0.08$ 掉到 $0.04$，**半损于头部、Qini 无感**（头部加权版立捕）。**校准的快速检查**：模型预测 top 桶 CATE $= +0.10$、实测 $+0.08$（高估 25%）。排序仍可用、**绝对值按 0.8 折算后才能进预算求解器**（第 14 节的接口纪律）。

## 13.5 小结

无真值的评估走“排序自洽”：柱状图看头部、增益曲线定投放比例、AUUC/Qini 做模型总账（Qini 对组间失衡稳健、但头部不敏感且不考校准）；铁律是随机数据、终审是三臂。

至此 CATE 的“估”（第 10–12 节）与“评”（本节）齐备——下一节把它们接到钱上：四象限、预算分配与 ROI 复盘。

> **面试视角**：“没有真值怎么评 uplift 模型”是本节核心题，答排序自洽的思路：随机实验数据上按模型分数分组、柱状图看头部增量、增益曲线/AUUC/Qini 做总账。“Qini 与 AUUC 的区别”答组间基线处理（Qini 扣除随机线、对处理对照比例失衡更稳健）与各自的盲区（头部不敏感、不考校准）。“为什么必须随机数据”是铁律：观测数据上的 uplift 曲线本身带着混杂。“三臂终审”是什么（加一臂随机留存量校准绝对量）作为压轴。

## 参考文献

1. Radcliffe N J. Using control groups to target on predicted lift: building and assessing uplift models[J]. Direct Marketing Analytics Journal, 2007, 1(1): 14-28.
2. Gutierrez P, Gérardy J Y. Causal inference and uplift modelling: a review of the literature[C]//Proceedings of the 3rd International Conference on Predictive Applications and APIs. PMLR, 2017, 67.
3. Devriendt F, et al. Why you should stop predicting customer churn and start using uplift models[J]. Information Sciences, 2021, 548: 497-515.
4. Ai M, Li B, Gong H, et al. LBCF: a large-scale budget-constrained causal forest algorithm[C]//Proceedings of the ACM Web Conference 2022. Lyon: ACM, 2022.
