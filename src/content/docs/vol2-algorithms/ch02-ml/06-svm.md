---
title: 支持向量机
description: 从最大间隔的原问题出发，经拉格朗日对偶与 KKT 条件到达核技巧与软间隔——完整推导支持向量机的四层结构
---

平面上散布着正负两类点，能将它们分开的直线有无数条。支持向量机（Support Vector Machine, SVM）只认其中一条：与两类最近的样本都尽量远的那条。这个**最大间隔**准则带来一个反直觉的事实——边界的位置只由最近的少数样本决定，删掉其余样本重新训练，解不变。逻辑回归的梯度对每个样本求和（第 3 节），人人有份；SVM 的解只由边界近邻决定。两种哲学在这里形成对照。

本节沿一条完整的推导链展开：最大间隔的原问题规范化为凸二次规划（§6.1），拉格朗日对偶使数据只以内积出现（§6.2），KKT 条件揭示支持向量的稀疏性（§6.3），核技巧把线性方法送往高维（§6.4），软间隔容纳不可分数据（§6.5）；§6.6 做数值演算，§6.7 与逻辑回归对照收束。

## 6.1 最大间隔原问题

线性可分情形下，分离超平面 $(\boldsymbol{w}, b)$ 有无穷多个，SVM 选**间隔最大**的那个。先定量化“间隔”。样本点到超平面的几何距离为

$$
\gamma_i = \frac{y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b)}{\|\boldsymbol{w}\|},
\tag{6.1}
$$

（$y\in\{\pm1\}$ 的记法下，分类正确时分子为正。）数据集上的间隔取其最小：$\gamma = \min_i \gamma_i$。最大间隔准则为

$$
\max_{\boldsymbol{w}, b}\ \min_i \frac{y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b)}{\|\boldsymbol{w}\|}.
\tag{6.2}
$$

注意到 $(\boldsymbol{w}, b)$ 可整体缩放而不改变超平面与距离，取规范化 $\min_i y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) = 1$（最近的样本恰好落在函数间隔为 1 处，见图 2-11 的两条虚线），则式 (6.2) 化为 $\max\ 1/\|\boldsymbol{w}\|$，等价于其凸的倒数形式：

$$
\min_{\boldsymbol{w}, b}\ \tfrac{1}{2}\|\boldsymbol{w}\|^2 \quad \text{s.t.}\quad y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b) \ge 1,\ \ i=1,\dots,N.
\tag{6.3}
$$

这是带线性不等式约束的凸二次规划：目标凸、约束线性，局部最优即全局最优。**间隔的显式值**：在规范化下 $\gamma = 1/\|\boldsymbol{w}\|$，总间隔（两边界间宽度）为 $2/\|\boldsymbol{w}\|$。

![图 2-11 最大间隔与支持向量](./assets/svm-margin.svg)

## 6.2 拉格朗日对偶

式 (6.3) 原则上可直接求解，但对偶形式才是 SVM 的灵魂：核技巧只在对偶中可用。引入乘子 $\alpha_i \ge 0$，拉格朗日函数

$$
L(\boldsymbol{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\boldsymbol{w}\|^2 - \sum_{i=1}^{N}\alpha_i\Big[y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b) - 1\Big].
\tag{6.4}
$$

原问题等价于极小极大问题 $\min_{\boldsymbol{w},b}\max_{\boldsymbol{\alpha}\ge0} L$；对偶问题交换次序为 $\max_{\boldsymbol{\alpha}\ge0}\min_{\boldsymbol{w},b} L$。凸问题满足强对偶（Slater 条件在可分时成立），两者相等。先解内层：令偏导为零，

$$
\frac{\partial L}{\partial \boldsymbol{w}} = \boldsymbol{w} - \sum_i \alpha_i y_i \boldsymbol{x}_i = \boldsymbol{0} \;\Longrightarrow\; \boldsymbol{w} = \sum_i \alpha_i y_i \boldsymbol{x}_i, \qquad \frac{\partial L}{\partial b} = \sum_i \alpha_i y_i = 0.
\tag{6.5}
$$

代回式 (6.4) 是整条链里最容易出错的一步，把中间形态逐步摆出来。先把中括号按 $\boldsymbol{w}$ 与 $b$ 拆开：

$$
L = \tfrac{1}{2}\|\boldsymbol{w}\|^2 - \sum_{i=1}^{N}\alpha_i y_i\,\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i - b\sum_{i=1}^{N}\alpha_i y_i + \sum_{i=1}^{N}\alpha_i.
$$

含 $b$ 的整项被等式约束 $\sum_i \alpha_i y_i = 0$ 直接清零——截距从此退出对偶，只能等结构确定后由 KKT 条件反解（§6.3）。剩下的两项再各自展开成双重和：

$$
\tfrac{1}{2}\|\boldsymbol{w}\|^2 = \tfrac{1}{2}\sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_i\alpha_j y_i y_j\,\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x}_j,
\qquad
\sum_{i=1}^{N}\alpha_i y_i\,\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i = \sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_i\alpha_j y_i y_j\,\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x}_j.
$$

第二个等号处把 $\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i = \sum_j \alpha_j y_j\,\boldsymbol{x}_j^{\mathsf{T}}\boldsymbol{x}_i$ 代入，再用内积的对称性 $\boldsymbol{x}_j^{\mathsf{T}}\boldsymbol{x}_i = \boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x}_j$，两个双重和便完全相同。于是系数 $\tfrac12 - 1 = -\tfrac12$ 把二次项与交叉项合成一份，对偶问题即为

$$
\boxed{\ \max_{\boldsymbol{\alpha}}\ \sum_{i=1}^{N}\alpha_i - \tfrac12\sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_i\alpha_j y_i y_j\,\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x}_j \quad \text{s.t.}\ \ \sum_i \alpha_i y_i = 0,\ \alpha_i \ge 0.\ }
\tag{6.6}
$$

对偶问题 (6.6) 仍是凸二次规划，但注意它的**全部数据只以内积 $\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x}_j$ 的形式出现**：这一形态是核技巧的接口（§6.4）。

求解用序贯最小优化（SMO）算法：每次只优化两个乘子、解析更新、循环至收敛。之所以固定两个，是因为等式约束 $\sum_i\alpha_iy_i=0$ 之下单独改动一个乘子必然破坏可行性；两个一起动，才能一增一减地守住等式。

## 6.3 KKT 条件与支持向量

凸二次规划的 KKT 条件（最优解处互补松弛成立）：

$$
\alpha_i \ge 0,\quad y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) - 1 \ge 0,\quad \alpha_i\big[y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b)-1\big] = 0.
\tag{6.7}
$$

第三式是钥匙，它二选一：

- $\alpha_i > 0 \Rightarrow y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) = 1$：**该样本恰好落在间隔边界上**，称为**支持向量**；
- $y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) > 1 \Rightarrow \alpha_i = 0$：间隔之外的样本对解零贡献。

结合式 (6.5)，$\boldsymbol{w} = \sum_i \alpha_iy_i\boldsymbol{x}_i$ 只由支持向量加权组成：**删掉所有非支持向量重新训练，解不变**（图 2-11 中被圈出的点即全部信息）。

预测函数同样稀疏：$f(\boldsymbol{x}) = \sum_{i\in SV}\alpha_iy_i\boldsymbol{x}_i^{\mathsf{T}}\boldsymbol{x} + b$，只需对支持向量算内积。

与逻辑回归“人人贡献梯度”形成对照：hinge 损失的间隔不敏感区（第 1 节图 2-1）在对偶解里兑现为系数的稀疏性。

## 6.4 核技巧

线性不可分的数据映射到高维后往往可分。设映射 $\phi:\mathcal{X}\to\mathcal{H}$，对偶问题 (6.6) 与预测函数中的内积全部替换为 $\langle\phi(\boldsymbol{x}_i), \phi(\boldsymbol{x}_j)\rangle$。**核技巧的核心观察**：若能直接给出二元函数 $K(\boldsymbol{x}, \boldsymbol{x}') = \langle\phi(\boldsymbol{x}), \phi(\boldsymbol{x}')\rangle$ 的解析式，则**全程无需显式构造 $\phi$ 与 $\mathcal{H}$**：高维映射的计算被压缩为一次核函数求值。例如多项式核 $K=(\boldsymbol{x}^{\mathsf{T}}\boldsymbol{x}'+c)^2$ 对应把二维特征映到关于 $(x_1^2, \sqrt2 x_1x_2, x_2^2, \dots)$ 的空间，直接算核是 $O(d)$，显式映射后内积是 $O(d^2)$。

什么样的 $K$ 合法？Mercer 定理给出充分条件：$K$ 连续、对称，且对任意有限样本集，核矩阵 $\boldsymbol{K} = [K(\boldsymbol{x}_i,\boldsymbol{x}_j)]$ 半正定。

常用核：线性核（不映射）、多项式核 $(\gamma\boldsymbol{x}^{\mathsf{T}}\boldsymbol{x}'+r)^p$、**高斯核（RBF）** $\exp(-\gamma\|\boldsymbol{x}-\boldsymbol{x}'\|^2)$：对应无穷维映射，$\gamma$ 控制边界的局部性。$\gamma$ 大时每个训练点附近各自形成一块边界，方差急剧增长，与 kNN 取小 $k$ 时的高方差同源。

核技巧的适用面超出 SVM：任何“数据只以内积进入”的算法都可核化（核 kNN、核 PCA、核岭回归），这个推广面正是它被称作“技巧”而非“模型”的原因。

## 6.5 软间隔

严格可分要求数据无噪声重叠——过于奢侈。软间隔允许个别样本违反间隔约束，引入松弛变量 $\xi_i \ge 0$（记录违反程度）与惩罚系数 $C$：

$$
\min_{\boldsymbol{w},b,\boldsymbol{\xi}}\ \tfrac12\|\boldsymbol{w}\|^2 + C\sum_i \xi_i \quad \text{s.t.}\quad y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i+b) \ge 1 - \xi_i,\ \ \xi_i \ge 0.
\tag{6.8}
$$

**消去松弛变量。** 固定 $(\boldsymbol{w}, b)$ 时，式 (6.8) 关于 $\boldsymbol{\xi}$ 逐样本可分，每个 $\xi_i$ 在下界处取最小：

$$
\xi_i^{*} = \max\big(0,\ 1 - y_i f(\boldsymbol{x}_i)\big).
$$

代回后约束并入目标，问题化为无约束形式

$$
\min_{\boldsymbol{w},b}\ \tfrac12\|\boldsymbol{w}\|^2 + C\sum_{i=1}^{N}\max\big(0,\ 1 - y_i(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b)\big),
$$

即**正则化的 hinge 损失经验风险**：hinge 承担误差（第 1 节），L2 承担复杂度，$C$ 是两者的汇率。注意这正意味着软间隔没有另立门户：它就是“损失 + 正则”骨架在 hinge 损失下的实例，约束写法与损失写法在数值上完全等价。

对偶问题形式不变，仅约束改为 $0 \le \alpha_i \le C$：上界 $C$ 限制单个样本对 $\boldsymbol{w}$ 的贡献，防止单个离群点主导解；对偶推导中多出的乘子恰好合出这个盒约束。

KKT 的三分支相应变为：$\alpha_i=0$（间隔外）、$0<\alpha_i<C$（间隔边界上）、$\alpha_i = C$（间隔内或错分）。

$C\to\infty$ 退回硬间隔；$C$ 过小则欠拟合。

$C$ 与 RBF 的 $\gamma$ 是调参的两大主旋钮，配交叉验证。

## 6.6 数值演算示例

**两点硬间隔。** 一维两类各一个样本：$x_1 = 1$（$y_1=+1$）与 $x_2 = -1$（$y_2=-1$），决策函数 $f(x) = wx + b$。不妨设 $w > 0$。两点问题在反射 $x \mapsto -x$ 下不变，且为凸问题，故最优解可取对称形态 $b = 0$。两条间隔约束此时相同，都是 $w \ge 1$；最小化 $\tfrac12 w^2$ 得

$$
w^{*} = 1, \qquad b^{*} = 0,
$$

间隔 $2/|w| = 2$，两点都落在间隔边界上，都是支持向量。对偶侧由式 (6.5) 复原乘子：$w = \alpha_1 y_1 x_1 + \alpha_2 y_2 x_2 = \alpha_1 + \alpha_2$（注意 $y_2x_2 = (-1)\times(-1) = +1$，两项同号，这是手推时最常见的符号失误），配合等式约束 $\alpha_1 - \alpha_2 = 0$ 解得 $\alpha_1 = \alpha_2 = \tfrac12$。

**加入噪声点后，硬间隔先分情形。** 现加入第三个样本 $x_3 = 0.5$（$y_3 = -1$，正类点左侧的负类噪声）。硬间隔并非无解：阈值落在 $(0.5, 1)$ 内即可分开，代价是间隔收窄。按“哪两个样本落在间隔边界上”枚举：

- **情形一（$x_1, x_2$ 在边界上）**：候选即原解 $w=1,\ b=0$。检验 $x_3$：$y_3 f(x_3) = -0.5 < 1$，违反，候选出局。
- **情形二（$x_1, x_3$ 在边界上）**：联立 $w + b = 1$ 与 $-(0.5w + b) = 1$，解得 $w = 4,\ b = -3$。检验 $x_2$：$y_2 f(x_2) = 7 \ge 1$，可行。
- **情形三（$x_2, x_3$ 在边界上）**：联立 $w - b = 1$ 与 $-(0.5w + b) = 1$，得 $w = 0$，退化不可行。

硬间隔解为情形二：$w^{*}=4$、$b^{*}=-3$，间隔从 2 收窄到 $2/4 = 0.5$，支持向量换成 $x_1$ 与 $x_3$。对偶侧可复核：$\alpha_2 = 0$（$x_2$ 在间隔外），由 $w = \alpha_1 + \alpha_2 - 0.5\alpha_3$ 与 $\alpha_1 - \alpha_2 - \alpha_3 = 0$ 解得 $\alpha_1 = \alpha_3 = 8$。间隔收窄的代价直接写进目标：$\tfrac12 w^2$ 从 $0.5$ 涨到 $8$。

**软间隔的情形分析（$C=10$）。** 硬间隔解以 $8$ 的复杂度代价换取“无人违约”；软间隔允许另一条路：保持较宽的边界，为违约样本付罚金。把每个 $\xi_i$ 压到下界后，目标只剩 $w$ 与 $b$。先固定 $w$ 优化 $b$：$\xi_1 = (1 - w - b)^{+}$ 随 $b$ 递减，$\xi_3 = (1 + 0.5w + b)^{+}$ 随 $b$ 递增，两者之和在交叉处最小，解得 $b^{*} = -0.75w$，此时 $\xi_1 = \xi_3 = 1 - 0.25w$（$x_2$ 只要在 $w \ge \tfrac47$ 内就不违约，更小的 $w$ 只会让目标更高）。代入后按“$w$ 是否大到人人守约”分两支：

- **支一（$w \ge 4$，无人违约）**：目标就是 $\tfrac12 w^2$，单调上升，支内最小在左端点 $w = 4$，取值 $8$。
- **支二（$w < 4$，$x_1$ 与 $x_3$ 违约）**：目标 $\tfrac12 w^2 + 10\,(2 - 0.5w)$，导数 $w - 5$ 在本支恒为负，目标随 $w$ 上升而下降，支内最小被推向右端点 $w \to 4$。

两支恰在 $w = 4$ 处衔接，故 $C=10$ 的最优解就是硬间隔解 $w^{*}=4$、$b^{*}=-3$、全部 $\xi_i = 0$；对偶侧 $\alpha_1 = \alpha_3 = 8 < C$，正落在“间隔边界上”的 KKT 分支。罚金汇率 $C=10$ 太高，模型宁可收窄间隔也不付罚金。

**$C$ 的杠杆。** 支二目标的驻点是 $w = C/2$：$C < 8$ 时驻点落进支内，模型转向付罚金；$C \ge 8$ 时支内无驻点，最优被推回 $w = 4$ 的硬间隔解。取 $C = 4$ 演算前者：$w^{*} = 2$、$b^{*} = -1.5$、$\xi_1 = \xi_3 = 0.5$，目标 $\tfrac12 \cdot 4 + 4 \times 1 = 6 < 8$，模型付罚金保住加宽的间隔（$2/2 = 1$ 对 $0.5$）。对偶侧恰有 $\alpha_1 = \alpha_3 = C = 4$（两个违约样本都顶到盒约束上），$w = 4 - 0.5 \times 4 = 2$ 复核一致。这个三点问题把软间隔的机制压到最纯的形态：噪声点要么按 $C\xi$ 计价，要么按收窄的间隔计价，$C$ 正是两种定价的汇率。

## 6.7 与逻辑回归的对照及工程注记

**表 2-10　SVM 与逻辑回归的对照**

| | SVM（hinge + L2） | 逻辑回归（交叉熵） |
|---|---|---|
| 关心的样本 | 支持向量（边界附近） | 全体（误差驱动） |
| 概率输出 | 无（需 Platt 校准后处理） | 天然输出 |
| 核技巧 | 结构内建 | 不自然（需显式特征映射） |
| 解的稀疏性 | 对偶系数稀疏 | 稀疏需靠 L1 |

工程现状需要诚实面对：大规模工业场景（第三卷）中 SVM 已基本让位于 GBDT 与深度模型，原因是 SMO 的计算量随样本数增长很快，且多分类需要拼装多个二分类器（one-vs-rest）。

但它的概念遗产延续甚广：“最大间隔”的思想进入 margin loss 与对比学习的间隔项，“只有边界样本重要”进入难例挖掘（第三卷 hard negative），核方法进入注意力机制的相似度函数与各类核化变体。

## 6.8 小结

SVM 的推导链环环相扣：最大间隔规范化为凸二次规划（式 (6.3)），对偶化使数据只以内积出现（式 (6.6)），KKT 互补松弛兑现支持向量的稀疏性（式 (6.7)），核技巧在不构造 $\phi$ 的前提下享用高维（Mercer 条件），软间隔把它重写为正则化 hinge（式 (6.8)）。概念上最值得带走的是它与逻辑回归的分工：一个只看边界、一个人人有份，一个无概率、一个天生校准。下一节的决策树以递归划分实现非线性，走上与核方法不同的另一条路线。

> **面试视角**：SVM 推导链是机器学习面试推导题的最高频考点之一。最大间隔的由来、对偶回代的逐步消项、KKT 三分支与支持向量的对应、核函数合法性的 Mercer 条件、软间隔与正则化 hinge 的等价，每一环都可能被单独要求在白板上重推；$C$ 与 $\gamma$ 的调参语义、SVM 与逻辑回归的选型对照也是常见概念题。建议按本节顺序完整推演一遍，重点练 §6.2 的回代消项与 §6.6 的情形分析。

## 参考文献

1. 李航. 统计学习方法[M]. 2版. 北京: 清华大学出版社, 2019.
2. Cortes C, Vapnik V. Support-vector networks[J]. Machine Learning, 1995, 20(3): 273-297.
3. Platt J C. Sequential minimal optimization: a fast algorithm for training support vector machines[R]. Redmond: Microsoft Research, 1998.
4. Platt J C. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods[M]//SMOLA A J, BARTLETT P, SCHÖLKOPF B, et al. Advances in large margin classifiers. Cambridge, MA: MIT Press, 1999: 61-74.
5. Hastie T, Tibshirani R, Friedman J. The elements of statistical learning: data mining, inference, and prediction[M]. 2nd ed. New York: Springer, 2009.
