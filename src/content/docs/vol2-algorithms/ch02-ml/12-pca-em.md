---
title: PCA降维与EM算法
description: 主成分分析的两个等价动机（最近重构与最大可分）与协方差特征分解的解，EM 算法的收敛性与它在 GMM/K-Means 中的实例——降维与隐变量的通用框架
---

# 12 PCA 降维与 EM 算法

高维数据有两个代价：计算与存储按维数增长，而"维度灾难"（第 5 节 §5.7）还让距离与密度这些几何概念本身退化。降维的正当性问题因此分两层：**能不能压**（数据的有效维度是否本来就低——样本往往聚集在某个低维流形附近）与**怎么压**（保留什么、扔掉什么）。主成分分析（Principal Component Analysis, PCA）对第二问给出最优线性答案，且它同时是"压缩表示"与"去相关"两种用途的公共解。本节推导它的两个等价动机与显式解（§12.1–§12.2），讨论用法与边界（§12.3），随后转向本节另一半——处理**隐变量**的通用工具 EM 算法（§12.4），它已在第 11 节 GMM/K-Means 中出场两次，此处补全理论框架。

## 12.1 两个等价动机

设数据中心化后的样本矩阵 $\boldsymbol{X}\in\mathbb{R}^{N\times d}$（每行一个样本，列均值已减为零——**中心化必须先做**，否则第一主成分会被均值方向绑架）。要找一个 $d'$ 维（$d'\ll d$）的线性表示。

**动机一：最近重构**。用 $d'$ 个正交单位基 $\{\boldsymbol{v}_j\}$ 张成子空间，样本在其上的投影 $\hat{\boldsymbol{x}}$ 作为重构，最小化重构误差

$$
\min_{\{\boldsymbol{v}_j\}}\ \sum_{i=1}^{N}\big\|\boldsymbol{x}_i - \hat{\boldsymbol{x}}_i\big\|^2, \qquad \hat{\boldsymbol{x}}_i = \sum_{j=1}^{d'}(\boldsymbol{v}_j^{\mathsf{T}}\boldsymbol{x}_i)\,\boldsymbol{v}_j.
\tag{12.1}
$$

**动机二：最大可分**。投影后坐标 $\boldsymbol{v}^{\mathsf{T}}\boldsymbol{x}$ 的方差 $\boldsymbol{v}^{\mathsf{T}}\boldsymbol{\Sigma}\boldsymbol{v}$（$\boldsymbol{\Sigma}=\tfrac1N\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$ 为样本协方差）最大化，约束 $\|\boldsymbol{v}\|=1$。

> **命题 12.1（两动机同解）** 两个问题的解相同：取 $\boldsymbol{\Sigma}$ 的前 $d'$ 大特征值对应的正交特征向量为主成分基。
>
> **证明梗概**（动机二）：拉格朗日形式 $\max \boldsymbol{v}^{\mathsf{T}}\boldsymbol{\Sigma}\boldsymbol{v} - \lambda(\boldsymbol{v}^{\mathsf{T}}\boldsymbol{v}-1)$，驻点条件 $\boldsymbol{\Sigma}\boldsymbol{v} = \lambda\boldsymbol{v}$——候选方向必是特征向量，代入目标值为 $\lambda$，故取最大特征值者；逐维做时正交性由特征向量的正交性自动满足（动机一的证明用恒等式"总散度 = 重构部分 + 残差"：$\sum\|\boldsymbol{x}_i\|^2 = \sum\|\hat{\boldsymbol{x}}_i\|^2 + \sum\|\boldsymbol{x}_i-\hat{\boldsymbol{x}}_i\|^2$，最小化残差即最大化投影散度——两动机由勾股分解缝合，与第 2 节命题 2.2 的分解同构）。$\blacksquare$

图 12-1(a) 展示二维的情形：$v_1$ 指向数据最分散的方向，一维投影点是"重构误差最小"的压缩表示；(b) 给出方差解释率——**特征值就是各主成分分到的方差配额**，降维损失了多少信息可精确报出（被丢弃的特征值之和）。

![图 12-1 PCA 主方向与方差解释率](./assets/pca-projection.svg)

## 12.2 算法与性质

> **算法 12.1（PCA）** (1) 中心化（可再标准化以消除量纲）；(2) 计算样本协方差 $\boldsymbol{\Sigma}=\tfrac1N\boldsymbol{X}^{\mathsf{T}}\boldsymbol{X}$；(3) 特征分解 $\boldsymbol{\Sigma}=\boldsymbol{V}\boldsymbol{\Lambda}\boldsymbol{V}^{\mathsf{T}}$；(4) 取前 $d'$ 个特征向量为基，投影 $\boldsymbol{Z} = \boldsymbol{X}\boldsymbol{V}_{d'}$。

三个性质随解而来：**去相关**（投影坐标的协方差为对角阵 $\boldsymbol{\Lambda}_{d'}$——各主成分两两不相关，这是它区别于"特征选择"的关键收益之一）；**最优线性重构**（命题 12.1）；**顺序性**（前 $k$ 个主成分是最优 $k$ 维解——加一个维度只需追加一个成分，不必重算）。数值上对大 $d$ 用 SVD 替代显式协方差分解（$\boldsymbol{X} = \boldsymbol{U}\boldsymbol{S}\boldsymbol{V}^{\mathsf{T}}$，右奇异向量即主成分），避免形成 $d\times d$ 矩阵。

**边界与局限**：PCA 是线性变换——弯曲流形（如"瑞士卷"）压不好，那是流形学习（Isomap/LLE）与自编码器的领地；主成分是**所有原始特征的线性组合**，可解释性弱于特征选择（第 18 节的分界线正在这里：要解释选特征，要压缩用 PCA）；方差小不等于无用——判别信息可能藏在低方差方向上（有监督的 LDA 对此修正：投影方向选"类间散度/类内散度"最大化）。

## 12.3 EM 算法：隐变量的通用解法

许多模型的似然里藏着**未观测的隐变量** $\boldsymbol{z}$：混合模型的簇归属、缺失数据的取值、主题模型的词主题。对数似然 $\ell(\theta)=\sum_i\ln\sum_{\boldsymbol{z}}p(\boldsymbol{x}_i,\boldsymbol{z}\mid\theta)$ 因 $\ln(\sum)$ 无闭式解。EM 的方案是**交替优化**：

> **算法 12.2（EM）** 重复直至收敛：
> **E 步**：$q^{(t)}(\boldsymbol{z}) \leftarrow p(\boldsymbol{z}\mid\boldsymbol{x};\theta^{(t)})$（当前参数下隐变量的后验）；
> **M 步**：$\theta^{(t+1)} \leftarrow \arg\max_\theta\ \sum_i\mathbb{E}_{q^{(t)}}\big[\ln p(\boldsymbol{x}_i,\boldsymbol{z}\mid\theta)\big]$（期望完全数据对数似然）。

> **命题 12.2（EM 单调性）** 每轮 E+M 不降低观测似然。
>
> **证明梗概**：对任意分布 $q$ 有 $\ell(\theta) = \sum_i\mathbb{E}_q\ln p(x_i,z;\theta) + \sum_i H(q_i) + \sum_i \mathrm{KL}\big(q_i(z)\,\|\,p(z\mid x_i;\theta)\big)$（Jensen 展开的精确版）。三项分解下：E 步取 $q$ 为当前后验使 KL 项为零（该项对 $\theta^{(t)}$ 达到最低可能值零）；M 步最大化第一项。两项操作都不使 $\ell$ 下降。$\blacksquare$

单调性保证收敛到**驻点**——通常是局部最优，初值敏感（第 11 节 K-Means/GMM 的初值问题正是它的表现）；标准补救是多次随机初始化取最优。第 11 节的两个实例在此归位：**GMM 是完整版 EM**（软责任 $\gamma_{iv}$ 即 $q$）、**K-Means 是硬归属的退化版**（等方差球形假设 + 后验取 argmax）。EM 的更多化身在后文出现：HMM 的前向-后向、主题模型的变分推断、甚至第 4 卷缺失数据的插补——认出"隐变量 + 交替两步"的骨架即可举一反三。

## 12.4 数值演算示例

**PCA 二维手算。** 四点（已中心化）：$(1,0.9),\ (0.9,1),\ (-1,-0.9),\ (-0.9,-1)$。样本协方差：

$$
\boldsymbol{\Sigma} = \frac14\begin{pmatrix} 1+0.81+1+0.81 & 0.9+0.9+0.9+0.9 \\ \cdot & 0.81+1+0.81+1 \end{pmatrix} = \begin{pmatrix} 0.905 & 0.9 \\ 0.9 & 0.905 \end{pmatrix}.
$$

对称结构（对角相等、反对角相等）使特征向量为 $(1,1)/\sqrt2$ 与 $(1,-1)/\sqrt2$，特征值 $\lambda_1 = 0.905+0.9 = 1.805$、$\lambda_2 = 0.005$。**方差解释率 $\lambda_1/(\lambda_1+\lambda_2) = 1.805/1.81 \approx 99.7\%$**——数据几乎完全在 $(1,1)$ 方向的直线上，一维投影（坐标 $(x_1+x_2)/\sqrt2$：$1.34,1.34,-1.34,-1.34$）只损失 $0.3\%$ 方差。此例同时演示了 PCA 的**去相关与去冗余**：两维原始特征高度共线（$x_1\approx x_2$），变换后 PC2 方差近零即"冗余维"的显式检出。

**EM 的一次迭代（伯努利抛币混合的经典例）**。两枚硬币 A、B 正面率 $\theta_A=0.6,\ \theta_B=0.5$，观测五组各 10 次抛掷的正面数 $k=(5,9,8,4,7)$，但每组用了哪枚硬币未知（隐变量）。E 步对每组算"来自 A 的后验"，以第一组 $k_1=5$ 为例：$p_A \propto 0.6^5 0.4^5\approx 7.96\times10^{-4}$（先验各半），$p_B \propto 0.5^{10}\approx 9.77\times10^{-4}$，后验 $q_A = 7.96/(7.96+9.77)\approx 0.45$——正面数居中的一组归属接近对半。$k_2=9$：$p_A\propto0.6^9 0.4\approx 4.03\times10^{-3}$，$p_B\propto 0.5^{10}$，$q_A\approx 0.80$——九个正面强烈指向 A。M 步以 $\{q\}$ 加权重估 $\theta_A = \sum_g q_g k_g\big/\sum_g q_g\cdot 10$，一轮后 $\theta$ 朝"分歧样本的软分摊"方向移动。这个例子（Do & Batzoglou, 2008）是 EM"软归属化解未知标签"的最小演示。

## 12.5 小结

PCA 由"最近重构"与"最大可分"两个动机在勾股分解下缝合为协方差特征分解（命题 12.1），特征值充当方差配额使信息损失可记账；它是线性的、组合新特征的，与"挑原始特征"的特征选择划清界限。EM 是隐变量世界的通用两步舞，单调性（命题 12.2）保证稳步但只到局部；GMM 与 K-Means 是它的一对软硬实例。两者在第三卷合流：用户 embedding 的降维检索（ANN 前的 PCA 预处理）与主题/分群模型，都是这两件工具的组合拳。

## 习题

1. 完成命题 12.1 动机二的完整证明（拉格朗日乘子 + 逐维归纳），并解释"中心化必须先做"的几何原因。
2. 证明投影坐标去相关：$\mathrm{Cov}(\boldsymbol{Z}) = \boldsymbol{\Lambda}_{d'}$（对角）；说明这与"白化"（whitening，再除以 $\sqrt{\lambda_j}$）一步之差在哪。
3. 由恒等式"总散度 = 重构 + 残差"补全动机一的证明，并说明它与第 2 节命题 2.2 的结构同源性。
4. 完成命题 12.2 的证明（写出 $\ell$ 的三项分解并验证 E、M 两步的作用），讨论 EM 收敛到鞍点而非极值点的可能性。
5. 将 §12.4 的抛币例子完整迭代两轮（E、M 各两次），追踪 $\theta_A, \theta_B$ 的移动方向，并说明若初值 $\theta_A=\theta_B$ 会发生什么。
6. 实践题：对一份 $d=50$ 的相关特征集，做 PCA 并绘制累计方差解释率曲线；分别用前 5 个主成分与随机 5 个原始特征喂给同一个下游模型，比较性能并解释差异（提示：判别信息未必在最大方差方向）。

## 参考文献

1. 周志华. 机器学习第 10 章"降维与度量学习"（PCA、k 近邻与流形学习）. 清华大学出版社, 2016.
2. Bishop, C. Pattern Recognition and Machine Learning, §12.1（PCA 的概率视角）与 §9.4（EM）。Springer, 2006.
3. Dempster, A., Laird, N., Rubin, D. Maximum Likelihood from Incomplete Data via the EM Algorithm. JRSS-B, 1977.
4. Do, C., Batzoglou, S. What is the expectation maximization algorithm? Nature Biotechnology, 2008（抛币例）.
