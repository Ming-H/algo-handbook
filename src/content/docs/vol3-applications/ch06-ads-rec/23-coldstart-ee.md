---
title: 冷启动与 EE 探索
description: 新广告/新流量作为分布外问题的四阶段阶梯、Bandit 三杰（epsilon-greedy/UCB/汤普森）的精算、上下文 Bandit 与元学习、平台补贴的凸优化扶持——用当下的确定收益换信息的哲学
---

新广告、新素材、新流量天然 **OOD**（分布外）——线上分布与训练分布不同导致精度下降，两条子路径：特征值域变化（新 ID）、分布漂移（人群结构变）。解法从规则到 Bandit 到元学习的四阶段阶梯；哲学内核只有一句：**探索 = 用当下的确定收益换信息**。

## 23.1 四阶段阶梯

**规则+简单模型**（保底曝光、内容特征预估）→ **EE 探索**（$\varepsilon$-greedy / UCB / 汤普森，平衡准确性与多样性）→ **元学习**（学一个“更聪明的 ID embedding 初始化”，新 ID 无数据也有靠谱初值，MAML 式跨任务迁移）→ **主动学习**（模型主动挑“最值得问的样本”）。工业主流停在第二阶段、第三阶段在头部平台规模化。

## 23.2 Bandit 三杰

**$\varepsilon$-greedy**：以 $\varepsilon$ 概率随机探索，简单、探索全盲目。**UCB**（置信上界）：选“收益上限”最大的臂：

$$
\text{score}_j = \bar x_j + \alpha\sqrt{\frac{\ln t}{T_j}},
\tag{23.1}
$$

均值 + **不确定度奖励**（选得少的臂不确定度大，自动补偿）；广告落地版加扶持系数与投放时长衰减。**汤普森采样**：每臂的 CTR 假设 Beta 后验、每次**从各臂后验抽一个样本**比大小，点击 +1 更新 $a$、未点更新 $b$，贝叶斯式乐观探索，多臂天然自适应（收敛快的臂后验尖、自然退场）。

**LinUCB**（上下文版）：臂的收益是特征的线性函数，个性化的探索（“对这类用户该探索哪个广告”）。**三杰的选型**：实现快选 $\varepsilon$、理论界好选 UCB、实践效果常选汤普森。

## 23.3 平台扶持的凸优化

系统性的新广告扶持（第 1 版素材的实战保留）：优化目标 = 新广告 eCPM 总和 + 冷启动总价值（长期收益贴现）的加权，凸函数、线上次梯度法求解。

**评估**：大盘/新广告消耗、**冷启动通过率**、两边的 eCPM 与 arpu。

UCB 类探索在某信息流场景把新广告冷启动成功率从约三成提到约六成，是 EE 选型的量级参考。

**EE 与第 5 章的暗线**：探索 = 拿流量做实验 = 信息收益的因果定价，LinUCB 的上置信界本质是“不确定性定价”。

## 23.4 数值演算示例

**汤普森的一步**：臂 A（后验 Beta(9, 11)，均值 0.45）、臂 B（Beta(2, 3)，均值 0.40），抽样 $A\sim0.52$、$B\sim0.61$ → 选 B（这次）；再抽 $A\sim0.48$、$B\sim0.30$ → 选 A，**随机化的选择自动分配探索**（B 的后验宽、抽出的样本波动大，被试的频率天然高）。**UCB 的账**：臂 A（均值 0.45、被选 100 次）、臂 B（均值 0.40、被选 5 次）、$t = 1000$：UCB$_A = 0.45 + \sqrt{\ln1000/100} = 0.45 + 0.26 = 0.71$；UCB$_B = 0.40 + \sqrt{\ln1000/5} = 0.40 + 1.18 = 1.58$，**B 胜**（不确定度补偿压过均值差），“没试过的值得试”。**扶持的拉锯**：新广告的期望 eCPM 低于大盘均值，不扶持则零流量零数据（死锁）；扶持流量 $p\%$ 的成本 = $p\% \times$（大盘 eCPM − 新广告 eCPM），换取通过率的提升（生态健康：广告主看到“能跑起来”才会持续投入）。

## 23.5 小结

冷启动作为 OOD 问题的阶梯解：规则兜底、Bandit 精算（三杰各有所长）、元学习给初始值、主动学习选样本；平台扶持把探索预算化（凸优化定价）。它与第 22 节在线学习的 mask embedding 构成冷启动的“样本侧 + 参数侧”双治。下一节：全系统的终极考题，线上线下一致性。

## 参考文献

1. Auer P, Cesa-Bianchi N, Fischer P. Finite-time analysis of the multiarmed bandit problem[J]. Machine Learning, 2002, 47(2/3): 235-256.
2. Chapelle O, Li L. An empirical evaluation of Thompson sampling[C]// Advances in Neural Information Processing Systems 24. 2011.
3. Li L, Chu W, Langford J, et al. A contextual-bandit approach to personalized news article recommendation[C]// Proceedings of the 19th International Conference on World Wide Web. 2010: 661-670.
