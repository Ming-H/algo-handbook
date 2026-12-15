---
title: 线性回归
description: 最小二乘的三重视角——代数（正规方程的闭式解）、概率（高斯噪声的极大似然）与几何（列空间的正交投影），及其病态条件与补救
---

# 2 线性回归

线性回归是统计学习中最古老的模型——高斯与勒让德在十九世纪初为天文观测问题提出最小二乘法时，"机器学习"这个词还要等两百年才出现。但它的价值远不止历史：本节将用**三个视角**审视同一个最小二乘解——代数视角给出闭式解、概率视角揭示它是一个极大似然估计、几何视角把它理解为高维空间中的正交投影。三重视角不是冗余的修辞：每一种视角都在后续章节中独立生长——代数视角通向广义逆与数值计算，概率视角通向逻辑回归与广义线性模型（§3），几何视角通向核方法（§6 SVM 的函数空间版本）。读懂本节，就读懂了"从一个准则推导出一个模型"的完整范式。

路线：§2.1 建立模型与最小二乘准则；§2.2 推导正规方程与闭式解，给出解存在唯一的条件；§2.3 完成高斯噪声下的极大似然推导；§2.4 论述投影与正交性；§2.5 为数值演算；§2.6 系统讨论正规方程的三个病态情形与补救；§2.7 与逻辑回归作对照收束。

## 2.1 模型与最小二乘准则

> **定义 2.1（线性回归模型）** 设 $\boldsymbol{x}\in\mathbb{R}^d$，线性回归假设
> $$
> f(\boldsymbol{x}) = \boldsymbol{w}^{\mathsf{T}}\boldsymbol{x} + b, \qquad \boldsymbol{w}\in\mathbb{R}^d,\ b\in\mathbb{R}.
> $$

这里"线性"指**关于参数线性**——特征可以是原始变量，也可以是任意固定的非线性变换（多项式基、对数变换等），只要参数以线性方式进入，本节全部结论都适用。这一自由度是线性模型用途广泛的根源之一。

给定训练集，以**残差平方和**为准则：

$$
J(\boldsymbol{w}, b) = \sum_{i=1}^{N}\big(y_i - \boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i - b\big)^2.
\tag{2.1}
$$

按第 1 节的语言，这是以 MSE 为损失的经验风险（差一个 $1/N$ 因子，不影响极值点）。为简化记号，以下将截距吸收进增广形式：令 $\tilde{\boldsymbol{x}}_i = (\boldsymbol{x}_i^{\mathsf{T}}, 1)^{\mathsf{T}}$、$\tilde{\boldsymbol{w}} = (\boldsymbol{w}^{\mathsf{T}}, b)^{\mathsf{T}}$，并以 $\boldsymbol{X}\in\mathbb{R}^{N\times(d+1)}$ 表示第 $i$ 行为 $\tilde{\boldsymbol{x}}_i^{\mathsf{T}}$ 的设计矩阵，则式 (2.1) 化为

$$
J(\tilde{\boldsymbol{w}}) = \|\boldsymbol{y} - \boldsymbol{X}\tilde{\boldsymbol{w}}\|_2^2.
\tag{2.2}
$$

## 2.2 正规方程与闭式解

对式 (2.2) 求梯度并令其为零。利用二次型的矩阵求导法则 $\nabla_{\boldsymbol{w}}\|\boldsymbol{y}-\boldsymbol{X}\boldsymbol{w}\|^2 = 2\boldsymbol{X}^{\mathsf{T}}(\boldsymbol{X}\boldsymbol{w} - \boldsymbol{y})$：

$$
\nabla J = 2\,\boldsymbol{X}^{\mathsf{T}}\big(\boldsymbol{X}\tilde{\boldsymbol{w}} - \boldsymbol{y}\big) \;=\; \boldsymbol{0}
\quad\Longleftrightarrow\quad
\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}\,\tilde{\boldsymbol{w}} = \boldsymbol{X}^{\mathsf{T}}\boldsymbol{y}.
\tag{2.3}
$$

式 (2.3) 即**正规方程**（normal equations）。它有显式的 Hessian $2\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X} \succeq 0$，目标为凸，驻点即全局极小。

> **命题 2.1** 当且仅当 $\boldsymbol{X}$ 列满秩时，正规方程解唯一，且
> $$
> \tilde{\boldsymbol{w}}^{*} = (\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X})^{-1}\,\boldsymbol{X}^{\mathsf{T}}\,\boldsymbol{y}.
> $$
> 当 $\boldsymbol{X}$ 列降秩时，解集为仿射子空间，全体解给出相同的预测值 $\hat{\boldsymbol{y}}$。
>
> **证明** $\boldsymbol{X}$ 列满秩 $\iff$ $\mathrm{rank}(\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}) = \mathrm{rank}(\boldsymbol{X}) = d+1$（经典秩恒等式），故 $\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$ 可逆，解唯一并如上。若列降秩，则 $\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$ 不可逆，但 $\boldsymbol{X}^{\mathsf{T}}\boldsymbol{y}$ 落在 $\boldsymbol{X}^{\mathsf{T}}$ 的列空间内，方程组相容、解存在但不唯一；任两解之差 $\boldsymbol{\delta}$ 满足 $\boldsymbol{X}\boldsymbol{\delta}=\boldsymbol{0}$，故预测 $\boldsymbol{X}\tilde{\boldsymbol{w}}$ 相同。$\blacksquare$

命题 2.1 的降秩分支说明：**预测值是良定义的，参数不是**——同一组预测可以由无穷多组权重给出。参数不可辨识正是"共线性"的形式化表述（§2.6）。

## 2.3 概率视角：高斯噪声下的极大似然

最小二乘准则为何合理？概率视角的回答：它是高斯噪声假设下极大似然的必然结果。假设

$$
y = \boldsymbol{w}^{\mathsf{T}}\boldsymbol{x} + b + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2)\ \text{独立同分布},
\tag{2.4}
$$

即 $y\mid\boldsymbol{x} \sim \mathcal{N}(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b,\ \sigma^2)$（图 2-2 给出直观：均值直线之上，每个位置叠一个等方差的高斯摆动）。似然函数为

$$
L(\tilde{\boldsymbol{w}}, \sigma^2) = \prod_{i=1}^{N}\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\Big(-\frac{(y_i - \tilde{\boldsymbol{w}}^{\mathsf{T}}\tilde{\boldsymbol{x}}_i)^2}{2\sigma^2}\Big).
\tag{2.5}
$$

取对数：

$$
\ell(\tilde{\boldsymbol{w}}, \sigma^2) = -\frac{N}{2}\ln(2\pi) - \frac{N}{2}\ln\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^{N}\big(y_i - \tilde{\boldsymbol{w}}^{\mathsf{T}}\tilde{\boldsymbol{x}}_i\big)^2.
\tag{2.6}
$$

对固定的 $\sigma^2$，前两项与 $\tilde{\boldsymbol{w}}$ 无关，第三项的系数 $-\tfrac{1}{2\sigma^2}$ 为负——**极大化对数似然等价于极小化残差平方和**，即最小二乘。反过来，$\sigma^2$ 的极大似然估计为 $\hat\sigma^2 = \tfrac{1}{N}\|\boldsymbol{y}-\boldsymbol{X}\hat{\tilde{\boldsymbol{w}}}\|^2$（残差平方的均值，习题 3）。

这一推导是第 1 节命题 1.2 的第一个实例：**高斯噪声 → MSE**。它同时给出最小二乘的适用边界：噪声须近似高斯（对称、薄尾）、同方差。重尾噪声下平方惩罚对离群点过度敏感——修正方向即 Huber（§1.2.2）；异方差场合则应加权最小二乘（以 $1/\sigma_i^2$ 为权重，习题 6）。

![图 2-2 高斯噪声假设下的似然视角](./assets/gauss-likelihood.svg)

## 2.4 几何视角：正交投影

将 $\boldsymbol{y}\in\mathbb{R}^N$ 视为 $N$ 维空间中的向量，$\boldsymbol{X}$ 的列张成 $d+1$ 维子空间 $\mathrm{col}(\boldsymbol{X})$。线性模型能输出的全部预测构成 $\{\boldsymbol{X}\tilde{\boldsymbol{w}}\} = \mathrm{col}(\boldsymbol{X})$——**最小二乘就是在这个子空间里找离 $\boldsymbol{y}$ 最近的点**。

> **命题 2.2** $\hat{\boldsymbol{y}} = \boldsymbol{X}\tilde{\boldsymbol{w}}^{*}$ 是 $\boldsymbol{y}$ 在 $\mathrm{col}(\boldsymbol{X})$ 上的正交投影；等价地，残差向量 $\boldsymbol{e} = \boldsymbol{y} - \hat{\boldsymbol{y}}$ 与 $\boldsymbol{X}$ 的每一列正交：$\boldsymbol{X}^{\mathsf{T}}\boldsymbol{e} = \boldsymbol{0}$。
>
> **证明** 正规方程 (2.3) 即 $\boldsymbol{X}^{\mathsf{T}}(\boldsymbol{y} - \boldsymbol{X}\tilde{\boldsymbol{w}}^{*}) = \boldsymbol{X}^{\mathsf{T}}\boldsymbol{e} = \boldsymbol{0}$，此为正交性。若存在 $\boldsymbol{u}\in\mathrm{col}(\boldsymbol{X})$ 更近，则 $\|\boldsymbol{y}-\boldsymbol{u}\|^2 = \|\boldsymbol{y}-\hat{\boldsymbol{y}}\|^2 + \|\hat{\boldsymbol{y}}-\boldsymbol{u}\|^2$（勾股定理，因 $\boldsymbol{y}-\hat{\boldsymbol{y}}$ 垂直于子空间而 $\hat{\boldsymbol{y}}-\boldsymbol{u}$ 属于子空间），故 $\hat{\boldsymbol{y}}$ 为最近点。投影矩阵 $\boldsymbol{P} = \boldsymbol{X}(\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X})^{-1}\boldsymbol{X}^{\mathsf{T}}$ 满足 $\boldsymbol{P}^{\mathsf{T}}=\boldsymbol{P}$、$\boldsymbol{P}^2=\boldsymbol{P}$。$\blacksquare$

"残差与每个特征正交"是极重要的诊断语言：最小二乘把 $\boldsymbol{y}$ 中**能被特征线性表出的部分**全部吸收进拟合值，剩下的残差与特征零相关。由此立得误差分解（习题 5）：$\|\boldsymbol{y}\|^2 = \|\hat{\boldsymbol{y}}\|^2 + \|\boldsymbol{e}\|^2$——总平方和 = 回归平方和 + 残差平方和，判定系数 $R^2$ 由此定义。

![图 2-1 最小二乘拟合与残差](./assets/ols-fit.svg)

## 2.5 数值演算示例

三点数据手算闭式解：$(x_i, y_i) \in \{(1,1),\ (2,2),\ (3,2)\}$。先中心化求斜率与截距（等价于正规方程的两变量版本）：$\bar x = 2$，$\bar y = 5/3$，

$$
\hat w = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2} = \frac{(-1)(-2/3) + 0\cdot(1/3) + (1)(1/3)}{(-1)^2+0^2+1^2} = \frac{2/3+1/3}{2} = \frac{1}{2},
\tag{2.7}
$$

$$
\hat b = \bar y - \hat w\,\bar x = \tfrac{5}{3} - 1 = \tfrac{2}{3}.
\tag{2.8}
$$

拟合直线 $\hat y = \tfrac{2}{3} + \tfrac{1}{2}x$。各点拟合值与残差：

| $x_i$ | $y_i$ | $\hat y_i$ | 残差 $e_i$ |
|---|---|---|---|
| 1 | 1 | 7/6 ≈ 1.167 | −1/6 |
| 2 | 2 | 5/3 ≈ 1.667 | +1/3 |
| 3 | 2 | 13/6 ≈ 2.167 | −1/6 |

验证正交性（命题 2.2 的实例）：$\sum_i e_i = -\tfrac16+\tfrac13-\tfrac16 = 0$（残差与常数列正交），$\sum_i x_i e_i = -\tfrac16+\tfrac23-\tfrac12 = 0$（残差与 $x$ 列正交）——两条正交条件逐项吻合。残差平方和 $\|\boldsymbol{e}\|^2 = \tfrac1{36}+\tfrac19+\tfrac1{36} = \tfrac{1}{18}$；且可验证任意微调 $(w,b)$ 都使该值增大（习题 2 要求以 $w = 0.6$ 为例验证）。

## 2.6 正规方程的三个病态情形与补救

**情形一：特征数超过样本数（$d+1 > N$）。** $\boldsymbol{X}$ 的秩至多为 $N < d+1$，$\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$ 必奇异，参数不可辨识。**情形二：特征共线。** 某特征是其余特征的（近似）线性组合时，$\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$ 严格奇异（或条件数巨大）——解存在但不唯一（或数值上剧烈摆动）。注意命题 2.1 的降秩分支：预测值不受影响，坏掉的是参数与解释；但在样本上再加一点噪声，预测也会随之剧震。**情形三：规模。** 显式求逆代价 $O((d+1)^3)$，高维不可承受。

三类补救各有对应：**岭回归**（第 16 节）以 $\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X} + \lambda\boldsymbol{I}$ 替代，恒正定——同时治理情形一与情形二，代价是有偏；**梯度下降类一阶方法**绕开求逆，治理情形三；**数值线性代数路线**以 QR 分解或 SVD 求解最小二乘（`lstsq` 的内部实现），不显式形成正规方程——条件数从 $\kappa(\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X})=\kappa(\boldsymbol{X})^2$ 改善为 $\kappa(\boldsymbol{X})$，是数值上的标准做法。

:::caution[工程提醒]
高维数据上手写 $(\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X})^{-1}$ 是常见的初学者事故：条件数平方级恶化 + $O(d^3)$ 成本。工程默认应走 SVD/QR 路径（`numpy.linalg.lstsq`、`sklearn.LinearRegression` 均如此），显式正规方程只用于教学与小规模推导。
:::

## 2.7 与逻辑回归的对照

本节与第 3 节构成广义线性模型的两个特例，对照如下：

| | 线性回归 | 逻辑回归 |
|---|---|---|
| 任务 | 回归 | 二分类 |
| $y\mid\boldsymbol{x}$ 分布 | 高斯 $\mathcal{N}(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b, \sigma^2)$ | 伯努利 $\mathrm{Bernoulli}(\sigma(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b))$ |
| 链接函数 | 恒等 | logit（sigmoid 的反函数） |
| 极大似然导出 | MSE（式 (2.6)） | 交叉熵（第 3 节式 (3.7)） |
| 求解 | 闭式解 / 凸优化 | 无闭式解，迭代优化 |

同一家族的两次实例化——这张表是第 3 节的预告，也是第 1 节命题 1.2 的二次落地。

## 2.8 小结

最小二乘在三个视角下是同一个解：代数上是正规方程的驻点（命题 2.1），概率上是高斯噪声的极大似然（式 (2.6)），几何上是 $\boldsymbol{y}$ 到列空间的正交投影（命题 2.2）。三重视角各有后续：似然视角通向逻辑回归与一般 GLM，投影视角通向核方法与函数空间最小二乘，而病态分析（共线、超定、规模）直接引出正则化——岭回归是下一站"正则化"一节的主角之一。掌握本节后，"换个分布假设就换个损失、换个损失就换个模型"的生成式思维已经就位。

## 习题

1. 完成式 (2.3) 的推导（从式 (2.2) 出发的矩阵求导），并验证增广形式与"斜率-截距"两变量版本（式 (2.7)）等价。
2. 在 §2.5 的数据上，取 $w=0.6,\ b=\bar y - 0.6\bar x$，计算残差平方和，验证它大于 $\tfrac{1}{18}$。
3. 对式 (2.6) 关于 $\sigma^2$ 求偏导，证明 $\hat\sigma^2_{\text{MLE}} = \tfrac1N\|\boldsymbol{e}\|^2$，并说明该估计是有偏的（期望为 $\tfrac{N-d-1}{N}\sigma^2$，无偏修正除以自由度）。
4. 证明命题 2.2 中的 $\boldsymbol{P}^2 = \boldsymbol{P}$，并解释幂等性的几何含义（投影两次等于投影一次）。
5. 由勾股分解 $\|\boldsymbol{y}\|^2 = \|\hat{\boldsymbol{y}}\|^2 + \|\boldsymbol{e}\|^2$ 定义判定系数 $R^2 = \|\hat{\boldsymbol{y}} - \bar y\mathbf{1}\|^2 / \|\boldsymbol{y} - \bar y\mathbf{1}\|^2$，说明它与"残差方差缩减比例"的等价性。
6. 实践题：给定一份 $N=500,\ d=200$ 且特征间存在强共线的回归数据，设计完整分析方案——共线性诊断（条件数/VIF）、解法选择（岭/lasso/SVD）、系数稳定性检验（bootstrap），并说明各步预期现象。

## 参考文献

1. 李航. 统计学习方法（第 2 版）第 1 章（最小二乘与经验风险）. 清华大学出版社, 2019.
2. Friedman, J., Hastie, T., Tibshirani, R. The Elements of Statistical Learning, §3.1–3.4 Linear Regression. Springer, 2009.
3. 周志华. 机器学习第 3 章"线性模型"（含正则化项的引入）. 清华大学出版社, 2016.
4. Golub, G. H., Van Loan, C. F. Matrix Computations, §5.3（最小二乘的 QR/SVD 求解）. Johns Hopkins University Press, 2013.
