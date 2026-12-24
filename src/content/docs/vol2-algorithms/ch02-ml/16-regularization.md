---
title: L1 与 L2 正则化
description: 岭回归与 Lasso 的三重身份——几何（约束区域与等高线的相遇方式决定稀疏）、优化（常数力度与成比例力度的次梯度）、概率（Laplace 与高斯先验的 MAP），以及弹性网与工程选型
---

基因表达数据常见 10000 个特征对 100 个样本的形态：特征远多于样本时，最小二乘解把噪声方向也拟合进去，权重剧烈震荡（第 2 节的病态三情形之一）。在目标函数里加一项 $\lambda\|\boldsymbol{w}\|_2^2$，把 $\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$ 从奇异拉回可逆，解立刻稳定——这一味惩罚项就是正则化（regularization）。

第 1 节的定义 1.5 把正则化安放进结构风险，第 15 节把它开成治方差的药，本节把它作为主角独立审判。正则项 $R(\boldsymbol{w})$ 取权重绝对值之和（L1，Lasso）还是平方和（L2，Ridge），差别贯穿几何、优化、概率三个层面，每层各有一套完整解释。三套解释互相印证，任何一套都能独立回答“L1 为什么造稀疏”。

## 16.1 形式定义：Ridge 与 Lasso

> **定义 16.1（Ridge 与 Lasso）** 线性模型的正则化估计为
> $$
> \hat{\boldsymbol{w}}_{\lambda} = \arg\min_{\boldsymbol{w}}\ \|\boldsymbol{y} - \boldsymbol{X}\boldsymbol{w}\|^2 + \lambda R(\boldsymbol{w}), \qquad R(\boldsymbol{w}) = \begin{cases}\|\boldsymbol{w}\|_2^2, & \text{Ridge（岭回归）},\\[2pt] \|\boldsymbol{w}\|_1, & \text{Lasso}.\end{cases}
> $$

等价的约束形式：$\min\|\boldsymbol{y}-\boldsymbol{X}\boldsymbol{w}\|^2$ s.t. $R(\boldsymbol{w})\le t$，其中 $\lambda$ 与 $t$ 一一对应（拉格朗日对偶）。Ridge 的闭式解直接由第 2 节正规方程改造：

$$
\hat{\boldsymbol{w}}_{\text{ridge}} = (\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X} + \lambda\boldsymbol{I})^{-1}\,\boldsymbol{X}^{\mathsf{T}}\boldsymbol{y}.
\tag{16.1}
$$

由 SVD 视角看得最透：设 $\boldsymbol{X}$ 的奇异值为 $s_j$，最小二乘把各主成分方向的响应放大 $1/s_j$（小奇异值方向急剧增长），Ridge 把放大系数压为 $\tfrac{s_j}{s_j^2+\lambda}$。小奇异值方向（脆弱方向）的收缩幅度最大，这正是它治理第 2 节病态三情形的机制。Lasso 没有闭式解（L1 不可导），由软阈值迭代求解，它的一维形式将在 §16.3 现形。

## 16.2 解释一（几何）：相遇方式决定稀疏

约束形式下，原目标的等高线（椭圆族，中心是最小二乘解）与约束区域相遇的位置即正则化解。L1 的约束区域是菱形，L2 是圆（图 2-21）。椭圆中心在约束外时，最优解是等高线与约束边界的切点：菱形的尖角集中在坐标轴上，等高线撞上角点的机会远大于撞上边；角点意味着某些分量恰好为零，即稀疏。圆形边界处处光滑、无方向偏好，切点落在任何方向的概率相近，权重被整体收缩而难恰好为零。

“撞上角点概率大”还可以精确化。角点与圆边界都是零测度位置，真正的差别在稳定性：目标扰动时，圆上的切点随扰动连续滑动，解连续变化；落在菱形角点上的解对扰动不敏感，一旦落定，相当范围的扰动都停在角上。**稀疏因此不仅是“更可能为零”，更是“为零后更稳定”**。这也解释了 Lasso 特征选择的可复现性陷阱：多个近共线特征中保留哪一个，取决于样本的微小扰动。

![图 2-21 L1 与 L2 的约束区域相切](./assets/l1-l2-geometry.svg)

## 16.3 解释二（优化）：两种收缩力度的力学

对单个权重的正则化“拉力”求导（次梯度）：L1 的拉力为 $\lambda\,\mathrm{sign}(w)$，L2 的拉力为 $2\lambda w$。**L1 是常数力度的钳子**：不管权重多小，每步都以固定力度把它拉向零，拉到即停，恰好为零；**L2 是成比例的弹簧**：权重越小拉力越小，渐近于零而不可达。一维软阈值公式把这一力学写成闭式（$\rho_j$ 为第 $j$ 个特征的投影相关量）：

$$
w_j^{\text{lasso}} = \mathrm{sign}(\rho_j)\,\max\big(|\rho_j| - \tfrac{\lambda}{2},\ 0\big) \quad\text{（软阈值）}, \qquad w_j^{\text{ridge}} = \frac{\rho_j}{1+\lambda}\quad\text{（等比缩放）}.
\tag{16.2}
$$

两个公式并排即见全部区别：**Lasso 对小系数直接清零**（$|\rho_j|\le\tfrac\lambda2$ 时），Ridge 对所有系数只按比例缩小、不置零。频率视角补充第三个参照：L0（非零个数）才是“真稀疏”的正则，但其组合优化是 NP 难；L1 是 L0 的最优凸松弛，既保留“零就是零”的性质，又把问题变成可解的凸规划。

## 16.4 解释三（概率）：两种先验的 MAP

第 1 节命题 1.3 已建立“正则项 = 先验的对数”。具体到两种制剂：

$$
\text{L2} \iff w_j \sim \mathcal{N}\big(0, \tfrac{1}{2\lambda}\big)\ \text{（高斯先验）}, \qquad \text{L1} \iff w_j \sim \mathrm{Laplace}\big(0, \tfrac{1}{\lambda}\big)\ \text{（拉普拉斯先验）}.
\tag{16.3}
$$

几何上，高斯密度的对数是抛物线（二次惩罚）；拉普拉斯密度在零点呈不可导的尖峰（对数绝对值）。先验在零点的尖峰把后验众数（MAP 解）频繁地钉在零上。三套解释至此闭合：几何的角点、优化的钳子、概率的尖峰，是同一现象在三个坐标系里的投影，逐层对照汇总于表 2-25。

**表 2-25　L1 与 L2 的逐层对照与选型**

| 层面 | L1（Lasso） | L2（Ridge） |
|---|---|---|
| 几何 | 菱形约束区域，角点在坐标轴上 | 圆形约束区域，边界光滑无偏好 |
| 优化 | 常数力度钳制，小系数直接置零 | 力度与权重成比例，整体收缩不置零 |
| 概率 | 拉普拉斯先验，零点不可导尖峰 | 高斯先验，零点光滑 |
| 稀疏性 | 稀疏，且为零后对扰动稳定 | 权重趋零而难恰好为零 |
| 强共线时 | 组内随机保留一个（选择不稳定） | 权重摊到相关特征上（系数稳定） |
| 典型用途 | 自动特征选择、高维稀疏 | 默认首选、病态设计的治理 |

## 16.5 数值演算示例

**闭式对照（一维无截距）**：$\boldsymbol{x}=(1,2)$，$\boldsymbol{y}=(1,2)$，投影相关量 $\rho = \tfrac{\boldsymbol{x}^{\mathsf{T}}\boldsymbol{y}}{\boldsymbol{x}^{\mathsf{T}}\boldsymbol{x}} = \tfrac{5}{5} = 1$。取 $\lambda = 1$：

- Ridge（式 (16.2) 右）：$w = \tfrac{1}{1+1} = 0.5$，减半但未置零；
- Lasso（式 (16.2) 左）：$|1| - 0.5 = 0.5 > 0$，$w = 0.5$，尚未置零；
- 取 $\lambda = 3$：Ridge $w = 1/4 = 0.25$；Lasso $\max(1-1.5, 0) = 0$，完成置零。

$\lambda$ 从 1 到 3，Ridge 只把系数从 0.5 温和缩小到 0.25，Lasso 则在 $\lambda=3$ 一档完成置零。软阈值公式里 $\max(\cdot, 0)$ 的截断就是“清零”的来源；两种正则的行为差异，全部写在这两个数字的对比里。

**几何切点验证**：原目标 $J=(w_1-1.2)^2 + 1.4\,(w_2-0.9)^2$（椭圆长轴沿 $w_1$），L1 约束 $\|w\|_1\le1$。无约束最优 $(1.2, 0.9)$ 的 $\|w\|_1=2.1>1$，解在边界上。检查角点 $(1,0)$：$J=0.04+1.134=1.174$；边上的候选 $(0.9,0.1)$：$J=0.09+1.014=1.104$ 更小。此例中椭圆中心恰在两轴之间的“中性区”，切点落在边而非角（不稀疏）。把中心改为 $(1.5, 0.7)$ 后，角点 $(1,0)$ 的 $J=0.25+0.686=0.936$ 优于同边界其他候选。**稀疏是否出现取决于等高线与菱形的相对姿态**，而非 L1 本身保证（这是对图 2-21 直觉的必要精化）。

## 16.6 工程注记

工程落地有六条注记：

- **先标准化**：正则对每个权重一视同仁的前提是特征同量纲，罚款前先统一币种。
- **默认 Ridge**：处处可导、数值友好；强共线时把权重摊到相关特征上，系数稳定可解释。
- **要自动特征选择或高维稀疏用 Lasso**：软阈值直接置零，选择是收缩的副产品。
- **两者兼需用弹性网**：惩罚取 $\lambda\big(\alpha\|\boldsymbol{w}\|_1 + \tfrac{1-\alpha}{2}\|\boldsymbol{w}\|_2^2\big)$（常用实现的参数化口径，$\alpha$ 为混合比例，不同实现的定义有差异）。Lasso 在组内强共线时随机保留一个，弹性网让组同进退，是对症修正。
- **$\lambda$ 由交叉验证扫**：对数网格搜索；CV 误差对 $\lambda$ 平缓时选 1-SE 法则（误差在最优一个标准误内取最大 $\lambda$，更简模型优先）。
- **报告纪律**：正则化后的系数不可与未正则化的直接比大小（尺度不同），比较须同 $\lambda$、同标准化口径。

与树系正则的对照收尾：XGBoost 的 $\gamma$、$\lambda$（第 9 节）是同一思想在“叶数与叶权”空间的实例化。“损失加惩罚”的骨架没有变，变的只是惩罚度量的对象——从权重向量换成了树的规模与叶权。

## 16.7 小结

L1 与 L2 是同一味药（结构风险的正则项）的两种制剂：菱形角点、常数钳力、拉普拉斯尖峰从几何、优化、概率三个房间描述同一只稀疏性；圆边界、比例弹簧、高斯钟则描述收缩而不置零的温和路线。Ridge 的 SVD 视角（压小奇异值方向）接通了第 2 节的病态分析，弹性网补上共线组的选择稳定性，$\lambda$ 的 CV 加 1-SE 法则是落地纪律。至此，第 15 节药方里最重要的那味药有了完整的药理说明。

> **面试视角**：“L1 为什么造稀疏”的追问可以层层深入——几何层答“菱形角点与等高线相切”，优化层答“常数力度拉到即停”，概率层答“拉普拉斯先验零点尖峰”。能讲出两套即属优秀，三套齐备并能互相印证是这个考点的完整答案；追问停止处（表 2-25 的选型行）正是工程层的加分项。

## 参考文献

1. Tikhonov A N. On the Stability of Inverse Problems[J]. Doklady Akademii Nauk SSSR, 1943, 39(5): 195-198（L2 正则化的数学源头，早于统计界的岭回归）.
2. Hoerl A E, Kennard R W. Ridge Regression: Biased Estimation for Nonorthogonal Problems[J]. Technometrics, 1970, 12(1): 55-67（岭回归的出处，病态设计的偏差估计）.
3. Donoho D L, Johnstone I M. Ideal Spatial Adaptation by Wavelet Shrinkage[J]. Biometrika, 1994, 81(3): 425-455（软阈值算子的出处）.
4. Tibshirani R. Regression Shrinkage and Selection via the Lasso[J]. Journal of the Royal Statistical Society: Series B (Methodological), 1996, 58(1): 267-288（Lasso 的出处，含几何与软阈值两套解释）.
5. Zou H, Hastie T. Regularization and Variable Selection via the Elastic Net[J]. Journal of the Royal Statistical Society: Series B (Statistical Methodology), 2005, 67(2): 301-320（弹性网的出处）.
6. Hastie T, Tibshirani R, Friedman J. The Elements of Statistical Learning: Data Mining, Inference, and Prediction[M]. 2nd ed. New York: Springer, 2009.
