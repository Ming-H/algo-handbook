---
title: PCA 降维与 EM 算法
description: 主成分分析的两个等价动机（最近重构与最大可分）与协方差特征分解的解，EM 算法单调性的证明与它在 GMM/K-Means 中的软硬实例，降维与隐变量的通用框架
---

用户画像表动辄上千个行为特征，其中近半在共线：看过的商品数上涨时，加购数多半同步上涨，真正独立的变化方向寥寥无几。高维的代价因此有两层：计算与存储按维数增长；“维度灾难”（第 5 节）还让距离与密度这些几何概念本身退化。

降维的正当性随之分两层。**能不能压**：数据的有效维度是否本来就低，样本往往聚集在某个低维流形附近。**怎么压**：保留什么、扔掉什么。主成分分析（PCA）对第二问给出最优线性答案，它同时是“压缩表示”与“去相关”两种用途的公共解。

本节推导 PCA 的两个等价动机与显式解（§12.1），讨论用法与边界（§12.2）；随后转向本节另一半，处理**隐变量**的通用工具 EM 算法（§12.3，它已在第 11 节 GMM/K-Means 中出场两次，此处补全理论框架）；§12.4 数值演算。

## 12.1 两个等价动机

设数据中心化后的样本矩阵 $\boldsymbol{X}\in\mathbb{R}^{N\times d}$，每行一个样本、列均值已减为零。**中心化必须先做**，否则第一主成分会被均值方向绑架。要找的是 $d'$ 维（$d'\ll d$）的线性表示。

**动机一：最近重构**。用 $d'$ 个正交单位基 $\{\boldsymbol{v}_j\}$ 张成子空间，样本在其上的投影 $\hat{\boldsymbol{x}}$ 作为重构，最小化重构误差

$$
\min_{\{\boldsymbol{v}_j\}}\ \sum_{i=1}^{N}\big\|\boldsymbol{x}_i - \hat{\boldsymbol{x}}_i\big\|^2, \qquad \hat{\boldsymbol{x}}_i = \sum_{j=1}^{d'}(\boldsymbol{v}_j^{\mathsf{T}}\boldsymbol{x}_i)\,\boldsymbol{v}_j.
\tag{12.1}
$$

**动机二：最大可分**。投影后坐标 $\boldsymbol{v}^{\mathsf{T}}\boldsymbol{x}$ 的方差 $\boldsymbol{v}^{\mathsf{T}}\boldsymbol{\Sigma}\boldsymbol{v}$（$\boldsymbol{\Sigma}=\tfrac1N\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$ 为样本协方差）最大化，约束 $\|\boldsymbol{v}\|=1$。

> **命题 12.1（两动机同解）** 两个问题的解相同：取 $\boldsymbol{\Sigma}$ 的前 $d'$ 大特征值对应的正交特征向量为主成分基。
>
> **证明**（动机二，先做一维 $d'=1$）。约束优化引入拉格朗日乘子 $\lambda$，目标为 $\boldsymbol{v}^{\mathsf{T}}\boldsymbol{\Sigma}\boldsymbol{v} - \lambda(\boldsymbol{v}^{\mathsf{T}}\boldsymbol{v}-1)$。对 $\boldsymbol{v}$ 求导置零：
> $$
> \boldsymbol{\Sigma}\boldsymbol{v} = \lambda\boldsymbol{v}.
> $$
> 驻点必是 $\boldsymbol{\Sigma}$ 的特征向量。代回目标值：$\boldsymbol{v}^{\mathsf{T}}\boldsymbol{\Sigma}\boldsymbol{v} = \boldsymbol{v}^{\mathsf{T}}\lambda\boldsymbol{v} = \lambda$，故取最大特征值对应的方向。取前 $d'$ 个时逐维追加：已选定前 $k$ 个后，第 $k{+}1$ 个在与它们正交的补空间内重复同一论证；对称矩阵不同特征值的特征向量天然正交，约束自动满足。
>
> （动机一）用勾股恒等式：
> $$
> \sum_{i}\|\boldsymbol{x}_i\|^2 = \sum_{i}\|\hat{\boldsymbol{x}}_i\|^2 + \sum_{i}\|\boldsymbol{x}_i-\hat{\boldsymbol{x}}_i\|^2,
> $$
> 左端与基的选取无关。于是最小化残差等价于最大化投影散度，两动机在同一个分解下统一（与第 2 节命题 2.2 的正交分解同构）。$\blacksquare$

历史注记：最近重构形式出自 Pearson（1901），最大方差形式出自 Hotelling（1933）；两者的同解即命题 12.1。

图 2-17(a) 展示二维的情形：$v_1$ 指向数据最分散的方向，一维投影点是“重构误差最小”的压缩表示；(b) 给出方差解释率：**特征值就是各主成分分到的方差配额**，降维损失了多少信息可精确报出（被丢弃的特征值之和）。

![图 2-17 PCA 主方向与方差解释率](./assets/pca-projection.svg)

## 12.2 算法与性质

> **算法 12.1（PCA）** (1) 中心化（可再标准化以消除量纲）；(2) 计算样本协方差 $\boldsymbol{\Sigma}=\tfrac1N\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$；(3) 特征分解 $\boldsymbol{\Sigma}=\boldsymbol{V}\boldsymbol{\Lambda}\boldsymbol{V}^{\mathsf{T}}$；(4) 取前 $d'$ 个特征向量为基，投影 $\boldsymbol{Z} = \boldsymbol{X}\boldsymbol{V}_{d'}$。

三个性质随解而来。**去相关**：投影坐标的协方差为对角阵 $\boldsymbol{\Lambda}_{d'}$，各主成分两两不相关，这是它区别于特征选择的关键收益。**最优线性重构**：即命题 12.1。**顺序性**：前 $k$ 个主成分就是最优 $k$ 维解，加一个维度只需追加一个成分，不必重算。

数值上对大 $d$ 用 SVD 替代显式协方差分解：$\boldsymbol{X} = \boldsymbol{U}\boldsymbol{S}\boldsymbol{V}^{\mathsf{T}}$，右奇异向量即主成分，避免形成 $d\times d$ 矩阵。

**边界与局限**。PCA 是线性变换，弯曲流形（如“瑞士卷”）压不好，那是流形学习与自编码器的领地。主成分是**所有原始特征的线性组合**，可解释性弱于特征选择，第 18 节的分界线正在这里：要解释选特征，要压缩用 PCA。方差小不等于无用，判别信息可能藏在低方差方向上；有监督的 LDA 对此修正，投影方向改选“类间散度/类内散度”最大化。各条边界连同替代路线收进表 2-16。

**表 2-16　PCA 的边界与替代路线**

| 需求 | 合适工具 | 理由 |
|---|---|---|
| 线性结构、压缩与去冗余 | PCA | 最优线性重构，损失按特征值记账 |
| 弯曲流形（瑞士卷） | 等距映射（Isomap）、局部线性嵌入（LLE）、自编码器 | 线性投影保不住弯曲结构的邻域 |
| 保留原始特征的可解释性 | 特征选择（第 18 节） | 主成分是线性组合，难解释 |
| 判别信息可能在低方差方向 | 线性判别分析（LDA） | 有监督，直取类间可分方向 |

## 12.3 EM 算法：隐变量的通用解法

许多模型的似然里藏着**未观测的隐变量** $\boldsymbol{z}$：混合模型的簇归属、缺失数据的取值、主题模型的词主题。对数似然 $\ell(\theta)=\sum_i\ln\sum_{\boldsymbol{z}}p(\boldsymbol{x}_i,\boldsymbol{z}\mid\theta)$ 因 $\ln(\sum)$ 无闭式解。EM 的方案是**交替优化**：

> **算法 12.2（EM）** 重复直至收敛：
> **E 步**：$q^{(t)}(\boldsymbol{z}) \leftarrow p(\boldsymbol{z}\mid\boldsymbol{x};\theta^{(t)})$（当前参数下隐变量的后验）；
> **M 步**：$\theta^{(t+1)} \leftarrow \arg\max_\theta\ \sum_i\mathbb{E}_{q^{(t)}}\big[\ln p(\boldsymbol{x}_i,\boldsymbol{z}\mid\theta)\big]$（期望完全数据对数似然）。

> **命题 12.2（EM 单调性）** 每轮 E+M 不降低观测似然。
>
> **证明**：对任意分布 $q$，对数似然可作三项分解（Jensen 不等式取等条件的精确版）：
> $$
> \ell(\theta) = \sum_i \mathbb{E}_{q_i}\big[\ln p(\boldsymbol{x}_i,\boldsymbol{z}\mid\theta)\big] + \sum_i H(q_i) + \sum_i \mathrm{KL}\big(q_i(\boldsymbol{z})\,\|\,p(\boldsymbol{z}\mid\boldsymbol{x}_i;\theta)\big).
> $$
> 第一项是 M 步要最大化的期望完全数据对数似然；第二项是 $q$ 的熵，与 $\theta$ 无关；第三项 KL 散度非负。E 步取 $q$ 为当前参数下的后验，KL 项达到其最低可能值零。M 步抬高第一项。两项操作都不使 $\ell$ 下降。$\blacksquare$

单调性保证收敛到**驻点**，通常是局部最优，初值敏感——第 11 节 K-Means/GMM 的初值问题正是它的表现；标准补救是多次随机初始化取最优。

第 11 节的两个实例在此归位：**GMM 是完整版 EM**（软责任 $\gamma_{iv}$ 即 $q$）、**K-Means 是硬归属的退化版**（等方差球形假设 + 后验取 argmax）。

EM 的更多化身在后文出现：HMM 的前向-后向、主题模型的变分推断、第 4 卷缺失数据的插补。认出“隐变量 + 交替两步”的骨架即可举一反三。

## 12.4 数值演算示例

**PCA 二维手算。** 四点（已中心化）：$(1,0.9),\ (0.9,1),\ (-1,-0.9),\ (-0.9,-1)$。样本协方差：

$$
\boldsymbol{\Sigma} = \frac14\begin{pmatrix} 1+0.81+1+0.81 & 0.9+0.9+0.9+0.9 \\ \cdot & 0.81+1+0.81+1 \end{pmatrix} = \begin{pmatrix} 0.905 & 0.9 \\ 0.9 & 0.905 \end{pmatrix}.
$$

对称结构（对角相等、反对角相等）使特征向量为 $(1,1)/\sqrt2$ 与 $(1,-1)/\sqrt2$。把 $(1,1)/\sqrt2$ 代入 $\boldsymbol{\Sigma}\boldsymbol{v}=\lambda\boldsymbol{v}$ 验证：

$$
\lambda_1 = 0.905+0.9 = 1.805, \qquad \lambda_2 = 0.905-0.9 = 0.005.
$$

方差解释率 $\lambda_1/(\lambda_1+\lambda_2) = 1.805/1.81 \approx 99.7\%$：数据几乎完全落在 $(1,1)$ 方向的直线上。一维投影取坐标 $z = (x_1+x_2)/\sqrt2$，四点得 $1.34, 1.34, -1.34, -1.34$，只损失 $0.3\%$ 方差。

此例同时演示了 PCA 的**去相关与去冗余**：两维原始特征高度共线（$x_1\approx x_2$），变换后 PC2 方差近零，即“冗余维”的显式检出。

**EM 的一次迭代（伯努利抛币混合的经典例）**。两枚硬币 A、B 正面率 $\theta_A=0.6,\ \theta_B=0.5$，观测五组各 10 次抛掷的正面数 $k=(5,9,8,4,7)$，每组用了哪枚硬币未知（隐变量）。E 步对每组算“来自 A 的后验”。以第一组 $k_1=5$ 为例（先验各半）：

$$
p_A \propto 0.6^5\times0.4^5 \approx 7.96\times10^{-4}, \qquad
p_B \propto 0.5^{10} \approx 9.77\times10^{-4}, \qquad
q_A = \frac{7.96}{7.96+9.77}\approx 0.45.
$$

正面数居中的一组归属接近对半。第二组 $k_2=9$ 则强烈指向 A：

$$
p_A \propto 0.6^9\times0.4 \approx 4.03\times10^{-3}, \qquad p_B \propto 0.5^{10}, \qquad q_A \approx 0.80.
$$

M 步以各组后验加权，重估两枚硬币的正面率：

$$
\theta_A^{\text{new}} = \frac{\sum_g q_g\, k_g}{\sum_g q_g\cdot 10}, \qquad \theta_B^{\text{new}} = \frac{\sum_g (1-q_g)\, k_g}{\sum_g (1-q_g)\cdot 10}.
$$

一轮迭代后 $\theta$ 朝“分歧样本软分摊”的方向移动。这个例子（Do 与 Batzoglou 2008 年给出）是 EM“软归属化解未知标签”的最小演示。

## 12.5 小结

PCA 由“最近重构”与“最大可分”两个动机在勾股分解下统一为协方差特征分解（命题 12.1），特征值充当方差配额使信息损失可记账；它是线性的、组合新特征的，与“挑原始特征”的特征选择划清界限。

EM 是隐变量世界的通用两步舞，单调性（命题 12.2）保证稳步但只到局部；GMM 与 K-Means 是它的一对软硬实例。

两者在第三卷合流：用户 embedding 的降维检索（ANN 前的 PCA 预处理）与主题、分群模型，都是这两件工具的组合拳。

> **面试视角**：PCA 高频三问：为什么必须中心化（否则第一主成分被均值方向绑架）、两个动机为何同解（勾股分解一句话讲完）、PCA 与特征选择及 LDA 的边界（组合新特征还是挑原始特征、无监督还是有监督）。EM 的必考题是“为什么单调”，写出 $\ell$ 的三项分解（命题 12.2）即完整；追问实例时，K-Means 与 GMM 的软硬对照是现成素材。

## 参考文献

1. 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.
2. Pearson K. On lines and planes of closest fit to systems of points in space[J]. The London, Edinburgh, and Dublin Philosophical Magazine and Journal of Science, 1901, 2(11): 559-572.
3. Hotelling H. Analysis of a complex of statistical variables into principal components[J]. Journal of Educational Psychology, 1933, 24(6): 417-441.
4. Dempster A P, Laird N M, Rubin D B. Maximum likelihood from incomplete data via the EM algorithm[J]. Journal of the Royal Statistical Society: Series B, 1977, 39(1): 1-38.
5. Bishop C M. Pattern Recognition and Machine Learning[M]. New York: Springer, 2006.
6. Do C B, Batzoglou S. What is the expectation maximization algorithm?[J]. Nature Biotechnology, 2008, 26(8): 897-899.
