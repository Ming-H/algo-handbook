---
title: 支持向量机
description: 从最大间隔的原问题出发，经拉格朗日对偶与 KKT 条件到达核技巧与软间隔——完整推导支持向量机的四层结构
---

# 6 支持向量机

逻辑回归的决策边界依赖**全部样本**的误差驱动（式 (3.11) 的梯度对每个样本求和）；支持向量机（Support Vector Machine, SVM）换一种哲学：好的边界只由**离它最近的少数样本**决定，其余样本一概与解无关。由此长出全书最漂亮的一棵推导树：最大间隔的原问题（§6.1）→ 拉格朗日对偶（§6.2）→ KKT 条件揭示支持向量的稀疏性（§6.3）→ 核技巧把线性方法送往高维（§6.4）→ 软间隔容纳不可分数据（§6.5）。这条链也是面试推导题的重灾区，本节把每一环补完整。

## 6.1 最大间隔原问题

线性可分情形下，分离超平面 $(\boldsymbol{w}, b)$ 有无穷多个，SVM 选**间隔最大**的那个。先定量化"间隔"。样本点到超平面的几何距离为

$$
\gamma_i = \frac{y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b)}{\|\boldsymbol{w}\|},
\tag{6.1}
$$

（$y\in\{\pm1\}$ 的记法下，分类正确时分子为正。）数据集上的间隔取其最小：$\gamma = \min_i \gamma_i$。最大间隔准则为

$$
\max_{\boldsymbol{w}, b}\ \min_i \frac{y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b)}{\|\boldsymbol{w}\|}.
\tag{6.2}
$$

注意到 $(\boldsymbol{w}, b)$ 可整体缩放而不改变超平面与距离，取规范化 $\min_i y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) = 1$（最近的样本恰好落在函数间隔为 1 处，见图 6-1 的两条虚线），则式 (6.2) 化为 $\max\ 1/\|\boldsymbol{w}\|$，等价于其凸的倒数形式：

$$
\min_{\boldsymbol{w}, b}\ \tfrac{1}{2}\|\boldsymbol{w}\|^2 \quad \text{s.t.}\quad y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b) \ge 1,\ \ i=1,\dots,N.
\tag{6.3}
$$

这是带线性不等式约束的凸二次规划——目标凸、约束线性，局部最优即全局最优。**间隔的显式值**：在规范化下 $\gamma = 1/\|\boldsymbol{w}\|$，总间隔（两边界间宽度）为 $2/\|\boldsymbol{w}\|$。

![图 6-1 最大间隔与支持向量](./assets/svm-margin.svg)

## 6.2 拉格朗日对偶

式 (6.3) 原则上可直接求解，但对偶形式才是 SVM 的灵魂——核技巧只在对偶中可用。引入乘子 $\alpha_i \ge 0$，拉格朗日函数

$$
L(\boldsymbol{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\boldsymbol{w}\|^2 - \sum_{i=1}^{N}\alpha_i\Big[y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b) - 1\Big].
\tag{6.4}
$$

原问题等价于 $\max_{\boldsymbol{w},b}\ \min$……确切地是 $\min_{\boldsymbol{w},b}\max_{\boldsymbol{\alpha}\ge0} L$；对偶交换次序为 $\max_{\boldsymbol{\alpha}\ge0}\min_{\boldsymbol{w},b} L$。凸问题满足强对偶（Slater 条件在可分时成立），两者相等。先解内层：令偏导为零，

$$
\frac{\partial L}{\partial \boldsymbol{w}} = \boldsymbol{w} - \sum_i \alpha_i y_i \boldsymbol{x}_i = \boldsymbol{0} \;\Longrightarrow\; \boldsymbol{w} = \sum_i \alpha_i y_i \boldsymbol{x}_i, \qquad \frac{\partial L}{\partial b} = \sum_i \alpha_i y_i = 0.
\tag{6.5}
$$

代回式 (6.4) 并整理（利用 $\|\boldsymbol{w}\|^2 = \sum_{i,j}\alpha_i\alpha_j y_iy_j\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x}_j$，交叉项与二次项相消一半，$b$ 项因约束 $\sum\alpha_iy_i=0$ 消失）：

$$
\boxed{\ \max_{\boldsymbol{\alpha}}\ \sum_{i=1}^{N}\alpha_i - \tfrac12\sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_i\alpha_j y_i y_j\,\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x}_j \quad \text{s.t.}\ \ \sum_i \alpha_i y_i = 0,\ \alpha_i \ge 0.\ }
\tag{6.6}
$$

对偶问题 (6.6) 仍是凸二次规划，但注意它的**全部数据只以内积 $\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x}_j$ 的形式出现**——这一形态是核技巧的接口（§6.4）。求解用 SMO（sequential minimal optimization）：每次只优化两个乘子、解析更新、循环至收敛——之所以固定两个，是因为等式约束 $\sum\alpha_iy_i=0$ 下单独动一个会破坏可行域（习题 4）。

## 6.3 KKT 条件与支持向量

凸二次规划的 KKT 条件（最优解处互补松弛成立）：

$$
\alpha_i \ge 0,\quad y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) - 1 \ge 0,\quad \alpha_i\big[y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b)-1\big] = 0.
\tag{6.7}
$$

第三式是钥匙，它二选一：

- $\alpha_i > 0 \Rightarrow y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) = 1$——**该样本恰好落在间隔边界上**，称为**支持向量**；
- $y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) > 1 \Rightarrow \alpha_i = 0$——间隔之外的样本对解零贡献。

结合式 (6.5)，$\boldsymbol{w} = \sum_i \alpha_iy_i\boldsymbol{x}_i$ 只由支持向量加权组成：**删掉所有非支持向量重新训练，解不变**（图 6-1 中被圈出的点即全部信息）。预测函数同样稀疏：$f(\boldsymbol{x}) = \sum_{i\in SV}\alpha_iy_i\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x} + b$，只需对支持向量算内积。与逻辑回归"人人贡献梯度"形成对照：hinge 损失的间隔不敏感区（第 1 节图 1-1）在对偶解里兑现为系数的稀疏性。

## 6.4 核技巧

线性不可分的数据映射到高维后往往可分。设映射 $\phi:\mathcal{X}\to\mathcal{H}$，对偶问题 (6.6) 与预测函数中的内积全部替换为 $\langle\phi(\boldsymbol{x}_i), \phi(\boldsymbol{x}_j)\rangle$。**核技巧的核心观察**：若能直接给出二元函数 $K(\boldsymbol{x}, \boldsymbol{x}') = \langle\phi(\boldsymbol{x}), \phi(\boldsymbol{x}')\rangle$ 的解析式，则**全程无需显式构造 $\phi$ 与 $\mathcal{H}$**——高维映射的计算被压缩为一次核函数求值。例如多项式核 $K=(\boldsymbol{x}^{\mathsf{T}}\boldsymbol{x}'+c)^2$ 对应把二维特征映到关于 $(x_1^2, \sqrt2 x_1x_2, x_2^2, \dots)$ 的空间（习题 5 要求写出对应 $\phi$），直接算核是 $O(d)$，显式映射后内积是 $O(d^2)$。

什么样的 $K$ 合法？Mercer 定理给出充分条件：$K$ 连续、对称，且对任意有限样本集，核矩阵 $\boldsymbol{K} = [K(\boldsymbol{x}_i,\boldsymbol{x}_j)]$ 半正定。常用核：线性核（不映射）、多项式核 $(\gamma\boldsymbol{x}^{\mathsf{T}}\boldsymbol{x}'+r)^p$、**高斯核（RBF）** $\exp(-\gamma\|\boldsymbol{x}-\boldsymbol{x}'\|^2)$——对应无穷维映射，$\gamma$ 控制边界局部性（大 $\gamma$ → 每个点自成一国 → 方差爆炸，与 kNN 小 $k$ 同病）。核技巧的适用面超出 SVM：任何"数据只以内积进入"的算法都可核化（核 kNN、核 PCA、核岭回归），这个推广面正是它被称作"技巧"而非"模型"的原因。

## 6.5 软间隔

严格可分要求数据无噪声重叠——过于奢侈。软间隔允许个别样本违反间隔约束，引入松弛变量 $\xi_i \ge 0$（记录违反程度）与惩罚系数 $C$：

$$
\min_{\boldsymbol{w},b,\boldsymbol{\xi}}\ \tfrac12\|\boldsymbol{w}\|^2 + C\sum_i \xi_i \quad \text{s.t.}\quad y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) \ge 1 - \xi_i,\ \ \xi_i \ge 0.
\tag{6.8}
$$

消去 $\boldsymbol{\xi}$（对每个 $i$，最优 $\xi_i = \max(0, 1 - y_if(\boldsymbol{x}_i))$），式 (6.8) 的损失形态恰为 $\tfrac12\|\boldsymbol{w}\|^2 + C\sum_i \max(0, 1-y_if(\boldsymbol{x}_i))$——**正则化的 hinge 损失经验风险**：hinge 承担误差（第 1 节），L2 承担复杂度，$C$ 是两者的汇率。对偶问题形式不变，仅约束改为 $0 \le \alpha_i \le C$（上界 $C$ 限制单个样本的影响力，防离群点独裁）。KKT 的三分支相应变为：$\alpha_i=0$（间隔外）、$0<\alpha_i<C$（间隔边界上）、$\alpha_i = C$（间隔内或错分）。$C\to\infty$ 退回硬间隔；$C$ 过小则欠拟合——$C$ 与 RBF 的 $\gamma$ 是调参的两大主旋钮，配交叉验证。

## 6.6 数值演算示例

一维两类各一点：$x_1 = 1$（$y_1=+1$），$x_2 = -1$（$y_2=-1$）。由对称性设解 $w > 0, b=0$。硬间隔约束：$w\cdot1 \ge 1$ 且 $-(-w) \ge 1$，即 $w \ge 1$；最小化 $w^2$ 得 $w^{*}=1,\ b^{*}=0$。间隔 $= 2/|w| = 2$，两点均落在边界上，都是支持向量，$\boldsymbol{w}=\alpha_1 y_1 x_1 + \alpha_2 y_2 x_2 = \alpha_1 - \alpha_2$，配合 $\alpha_1 = \alpha_2$（等式约束 $\sum\alpha_iy_i=0$）得 $\alpha_1=\alpha_2=\tfrac12$。

现加入一个噪声点 $x_3 = 0.5$（$y_3 = -1$，落入正类区域）。硬间隔无解。软间隔（$C=10$）：必须 $\xi_3 \ge 1 - y_3(w\cdot 0.5) = 1 + 0.5w \ge 1.5$，目标增 $10\xi_3$；仍由前两点对称得 $w$ 的最优权衡——总目标 $\tfrac12w^2 + 10(1+0.5w)$ 对 $w$ 求导为零给出 $w = -5 < 0$，与 $w>0$ 矛盾，说明该支不可行，取边界情况重解（习题 6 要求完成完整 KKT 求解，结论：$w^{*}$ 显著收缩、$x_3$ 以 $\alpha_3 = C$ 顶格、间隔带整体位移）。这个三点问题把"离群点以 $C$ 为上限拉扯边界"的机制压缩到了最纯的形态。

## 6.7 与逻辑回归的对照及工程注记

| | SVM（hinge + L2） | 逻辑回归（交叉熵） |
|---|---|---|
| 关心的样本 | 支持向量（边界附近） | 全体（误差驱动） |
| 概率输出 | 无（需 Platt 校准后处理） | 天然输出 |
| 核技巧 | 结构内建 | 不自然（需显式特征映射） |
| 解的稀疏性 | 对偶系数稀疏 | 稀疏需靠 L1 |

工程现状要诚实：大规模工业场景（第三卷）SVM 已基本让位于 GBDT 与深度模型——SMO 的复杂度随样本数不友好、多分类要拼装（one-vs-rest）。但它的概念遗产无处不在："最大间隔"的思想活在 margin loss 与对比学习的间隔项里，"只有边界样本重要"活在难例挖掘（第三卷 hard negative）里，核方法活在 kernelized 变体与注意力机制的相似度函数里。

## 6.8 小结

SVM 的推导链一气呵成：最大间隔规范化为凸二次规划（式 (6.3)），对偶化使数据以内积出现（式 (6.6)），KKT 互补松弛兑现支持向量的稀疏性（式 (6.7)），核技巧在不构造 $\phi$ 的前提下享用高维（Mercer 条件），软间隔把它重写为正则化 hinge（式 (6.8)）。面试中每一环都可能被单独抽出白板——建议按本节顺序把整条链推到肌肉记忆；而概念上，记住它与逻辑回归的分工：一个只看边界、一个人人有份，一个无概率、一个天生校准——两种哲学在后续章节的损失设计中反复转世。

## 习题

1. 由式 (6.2) 的 max-min 形式推导式 (6.3)，说明规范化 $\min_i y_i f(\boldsymbol{x}_i)=1$ 为何不失一般性，并导出总间隔 $2/\|\boldsymbol{w}\|$。
2. 完成式 (6.5) 到式 (6.6) 的代换与整理（注意交叉项消去与 $b$ 项消失的条件）。
3. 由 KKT 条件论证：非支持向量的删减不改变解；并说明支持向量个数与训练误差、泛化界的关系（提示：间隔错误率上界 $\frac{\mathbb{E}[\#\text{SV}]}{N}$ 的论证梗概）。
4. 说明 SMO 为何必须同时优化两个乘子；写出两乘子解析更新的推导骨架。
5. 写出 $K(\boldsymbol{x},\boldsymbol{x}') = (\boldsymbol{x}^{\mathsf{T}}\boldsymbol{x}')^2$ 在 $d=2$ 时对应的显式映射 $\phi$，并验证内积相等；再陈述 Mercer 定理并说明多项式核满足它。
6. 完成 §6.6 三点软间隔问题的完整 KKT 求解（分情形讨论哪些约束激活），给出 $w^{*}, b^{*}$ 与全部 $\alpha_i$ 的闭式解。
7. 实践题：在同一份中小规模数据上对比线性 SVM、RBF-SVM 与逻辑回归的精度、训练时间与概率校准（可靠性图），讨论各自适用面与超参敏感性。

## 参考文献

1. 李航. 统计学习方法（第 2 版）第 7 章"支持向量机". 清华大学出版社, 2019.
2. Cortes, C., Vapnik, V. Support-Vector Networks. Machine Learning, 1995.
3. Platt, J. Sequential Minimal Optimization: A Fast Algorithm for Training SVMs, 1998; Probabilistic Outputs for SVMs (Platt scaling), 1999.
4. Friedman, J., Hastie, T., Tibshirani, R. The Elements of Statistical Learning, §12（核方法与 SVM）. Springer, 2009.
