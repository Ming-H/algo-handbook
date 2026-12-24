---
title: 聚类与无监督学习
description: 从电商用户分群这类无标签场景出发：距离公理与内外部指标、K-Means 的收敛性与 EM 身份、GMM 的软归属、DBSCAN 的密度可达与层次聚类的三种链接，配以算法对数据形状适应性的系统实验
---

电商后台的用户行为表里躺着浏览、加购、下单、退款，却没有一列叫“价格敏感型”或“品牌忠诚型”。标签缺席，结构仍在：行为相似的用户天然在数据里聚堆。聚类（clustering）面对的就是这类数据，目标是把相似的样本归成簇，使簇内相似度高、簇间相似度低。

“先看看数据长什么样”的需求在工业中的出场率常被低估：用户分群、异常检测、素材去重、特征预训练、探查性数据分析，都是它的主场。

本节先形式化度量的基础（距离与相似度的公理，§11.1），再依次展开四类代表方法：K-Means（§11.2，并说明它的 EM 身份）、高斯混合模型（§11.3）、DBSCAN（§11.4）与层次聚类（§11.5）。§11.6 用三类典型数据系统比较四法对形状的适应性（图 2-16 是全节的实验总结），§11.7 数值演算。

## 11.1 距离与相似度：聚类的度量基础

> **定义 11.1（距离度量）** $d:\mathcal{X}\times\mathcal{X}\to\mathbb{R}_{\ge0}$ 若满足非负性（$d(x,y)\ge0$，等号当 $x=y$）、对称性（$d(x,y)=d(y,x)$）、直递性（三角不等式 $d(x,y)\le d(x,z)+d(z,y)$），则称距离度量。

最常用的是闵可夫斯基距离 $L_p(\boldsymbol{x},\boldsymbol{x}')=\big(\sum_j|x_j-x_j'|^p\big)^{1/p}$：$p=1$ 为曼哈顿距离、$p=2$ 为欧氏距离、$p\to\infty$ 为切比雪夫距离（各维最大差）。

**余弦相似度**只关心方向不关心模长，适合文本等高维稀疏向量；**Jaccard 系数**度量两集合交集与并集之比，适合购物篮、标签集这类集合数据。

两个实践要点。其一，量纲支配距离：未标准化的“收入（元）”将碾压“年龄”，聚类前必须归一化（第 5 节数值演算的同款教训）。其二，距离的选择是领域假设而非数学偏好：选错距离，再好的算法也分不出有意义的簇。

聚类结果没有标签可对照，评估分两路。**外部指标**（有参考划分时）如 Jaccard 系数、Rand 指数、FM 指数，度量结果与参考划分的吻合程度。**内部指标**（无参考时）量化“内紧外松”：DB 指数是簇内平均距离与簇间中心距离之比，越小越好；Dunn 指数是最小簇间距离与最大簇内直径之比，越大越好。

## 11.2 K-Means：迭代与它的 EM 身份

> **算法 11.1（K-Means / Lloyd 算法）** (1) 初始化 $k$ 个中心；(2) **分配**：每样本归入最近中心；(3) **更新**：每中心移到其成员均值；(4) 重复 (2)(3) 至中心不动。

其目标函数是**簇内平方和**（SSE）：

$$
J = \sum_{v=1}^{k}\sum_{\boldsymbol{x}\in C_v}\|\boldsymbol{x} - \boldsymbol{\mu}_v\|^2.
\tag{11.1}
$$

两步各自精确地下降 $J$。分配步给每个样本选最近中心，每一项距离都取到当前中心下的最小；更新步把中心移到成员均值，而均值恰是簇内平方和的最小点——对 $\boldsymbol{\mu}_v$ 求导置零给出 $\sum_{\boldsymbol{x}\in C_v}(\boldsymbol{x}-\boldsymbol{\mu}_v)=\boldsymbol{0}$，与第 2 节正规方程同一逻辑。

于是 $J$ 单调不增、算法必收敛，但只到**局部最优**：结果对初值敏感。$k$-means++ 的初始化即为此设计：首个中心随机取，后续中心按“离已有中心距离平方”加权抽取，使初始中心天然散开。

**K-Means 是 EM 的特例**，这是它最值得建立的连接。把簇标签看作隐变量 $z\in\{1,\dots,k\}$、簇中心看作参数 $\theta$，则算法是限制版的 EM：

- **E 步**（分配）：固定 $\theta$，取隐变量的“硬”估计 $z_i = \arg\min_v\|\boldsymbol{x}_i-\boldsymbol{\mu}_v\|^2$，等价于在“各簇等方差球形高斯”假设下取后验最大的簇；
- **M 步**（更新）：固定 $z$，极大化似然；高斯假设下的极大似然估计即簇内均值。

对应关系可以写成一句话：**K-Means = “等方差球形高斯混合 + 硬归属”的 EM**。

由此立刻读出它的三条天赋缺陷。其一，假设簇为凸球形，非凸形状无能为力（图 2-16 第二行）。其二，对离群点敏感，均值会被单个极端样本拉走；修正方向是改用中位数的 K-Medoids。其三，簇数 $k$ 需预设，选择用肘部法（$J$ 随 $k$ 变化的拐点）或轮廓系数。

历史注记：这一迭代形式由 MacQueen（1967）正式提出，思想更早见于 Lloyd 1957 年写就、1982 年方才发表的报告；$k$-means++ 出自 Arthur 与 Vassilvitskii（2007）。

## 11.3 高斯混合模型：软归属与完整 EM

GMM 假设数据由 $k$ 个高斯分量混合而成：$p(\boldsymbol{x}) = \sum_{v=1}^k \pi_v\,\mathcal{N}(\boldsymbol{x}\mid\boldsymbol{\mu}_v,\boldsymbol{\Sigma}_v)$，$\pi_v$ 为混合系数（和为 1）。对数似然 $\sum_i\ln\sum_v\pi_v\mathcal{N}(\boldsymbol{x}_i\mid\mu_v,\Sigma_v)$ 因 $\ln$ 内含**和**而无闭式解，正是 EM 的标准战场：

$$
\textbf{E 步：}\ \gamma_{iv} = \frac{\pi_v\,\mathcal{N}(\boldsymbol{x}_i\mid\mu_v,\Sigma_v)}{\sum_{u}\pi_u\,\mathcal{N}(\boldsymbol{x}_i\mid\mu_u,\Sigma_u)}; \qquad
\textbf{M 步：}\ \mu_v = \frac{\sum_i\gamma_{iv}\boldsymbol{x}_i}{\sum_i\gamma_{iv}},\ \ \pi_v = \frac{\sum_i\gamma_{iv}}{N}.
\tag{11.2}
$$

$\gamma_{iv}$ 是样本 $i$ 属于分量 $v$ 的**后验概率**，EM 文献称**责任**（responsibility）。它不做非此即彼的判决，给出的是软归属。协方差的 M 步为按 $\gamma$ 加权的样本协方差。

与 K-Means 的三点差异由式 (11.2) 直接读出。**椭圆簇**：$\Sigma_v$ 各不相同，可拉长可旋转，图 2-16 第一行 GMM 正确分离了各向异性程度的差异。**软边界**：重叠区给出归属概率而非强判。**密度模型**：可算任意点的密度，兼做异常检测。代价是参数量 $O(kd^2)$、同样局部最优且对初值敏感、分量数仍需预设。

## 11.4 DBSCAN：密度可达

基于密度的思路反转了问题的提法：簇不再围绕中心划分，而是从密度连通的区域生长出来。算法只需要两个参数：邻域半径 $\varepsilon$ 与密度阈值 $\mathrm{MinPts}$。

> **定义 11.2（核心对象与密度可达）** 若 $|\{ \boldsymbol{x}' : d(\boldsymbol{x},\boldsymbol{x}')\le\varepsilon\}| \ge \mathrm{MinPts}$，称 $\boldsymbol{x}$ 为核心对象；$\boldsymbol{x}$ 到 $\boldsymbol{y}$ **密度可达**指存在链 $\boldsymbol{x}=\boldsymbol{x}_0,\dots,\boldsymbol{x}_m=\boldsymbol{y}$，每环 $\le\varepsilon$ 且中间点皆核心。簇即密度可达关系的极大集合。

算法从任一未访问的核心对象出发，沿密度可达关系做宽度优先搜索（BFS）扩张成簇；既非核心、又不归属任何簇的样本标为**噪声**（图 2-16 第三列的灰色叉点）。

其结构性优势有三。**任意形状的簇**：月牙、条带这类形状在图 2-16 中只有它做对。**无需预设簇数**：簇数由数据自己长出来。**自带离群点出口**：噪声标记即现成的异常检测。

结构性代价同样明确。**密度不均的数据**（一密一疏两簇）用全局 $(\varepsilon,\mathrm{MinPts})$ 无法兼顾，HDBSCAN 以密度层次化解决。参数选择依赖 k-距离图：把每点到第 $\mathrm{MinPts}$ 近邻的距离排序，在曲线拐点处取 $\varepsilon$。

## 11.5 层次聚类：自底向上的合并

AGNES（凝聚式层次聚类）从每样本自成一群开始，反复**合并最近的两个簇**，直到达到预期数目。“最近”的定义即**链接**准则，它决定树的形态：

- **单链接**（簇间最小样本距离）：能顺着细桥追非凸形状，但有**链式效应**——一条稀疏链就把两个大簇连起来；
- **全链接**（最大距离）：保守，桥存在即拒绝合并，倾向紧凑球簇；
- **均链接**（平均距离）：折中，最常用。

输出是一棵**树状图**（dendrogram）。簇数留待剪树高度决定，肘部与不一致系数辅助。层次法 $O(N^2)$ 起步的内存与复杂度使它止步于中小规模；但“多分辨率看结构”的能力（不同剪高给不同粒度的分群）在用户分层等业务里独一份。

## 11.6 算法 × 数据形状：系统比较

图 2-16 用三类典型数据（各向同性高斯簇、非凸月牙、平行条带）×三种算法（K-Means、GMM、DBSCAN）给出全节的实验结论。**凸球形数据**三家皆可：K-Means 最快，GMM 额外给归属置信度。**非凸形状**只有密度法存活：K-Means 与 GMM 按中心或椭球切月牙，必错。**密度差异大的场景**连 DBSCAN 也要调参，或升级 HDBSCAN。

![图 2-16 聚类算法×数据形状](./assets/clustering-shapes.svg)

四类方法的假设、能力与代价收进表 2-15。选型顺口溜：**默认 K-Means（快、够用就停）→ 形状怪上 DBSCAN → 要概率和密度上 GMM → 要多分辨率上层次**。

**表 2-15　四类聚类方法对照**

| 方法 | 隐含假设 | 簇形状 | 簇数 | 离群点 | 规模 |
|---|---|---|---|---|---|
| K-Means | 凸球、等方差 | 球形 | 需预设 | 敏感（均值被拉走） | 大（每轮 $O(Nkd)$） |
| GMM | 高斯椭球 | 椭球 | 需预设 | 可借密度发警报 | 中大（参数 $O(kd^2)$） |
| DBSCAN | 密度连通 | 任意 | 自动 | 自带噪声出口 | 中（视索引 $O(N\log N)$ 至 $O(N^2)$） |
| 层次（AGNES） | 视链接准则 | 视链接 | 剪树定 | 视链接 | 中小（$O(N^2)$ 起） |

## 11.7 数值演算示例

一维六点 $\{1, 2, 3, 9, 10, 11\}$，$k=2$，初始中心 $\mu_1=1$、$\mu_2=9$。

**第一轮**：分配得 $\{1,2,3\}$（都离 1 近）与 $\{9,10,11\}$，更新得 $\mu_1=2$、$\mu_2=10$。**第二轮**：分配不变，中心不动，收敛。代入式 (11.1)：

$$
J = (1+0+1) + (1+0+1) = 4.
$$

换一组“坏”初值 $\mu_1=1$、$\mu_2=2$。第一轮：样本 9 到 2 更近（$|9-2|=7<|9-1|=8$），分配得 $\{1\}$ 与 $\{2,3,9,10,11\}$，更新得 $\mu_1=1$、$\mu_2=7$。第二轮：样本 3 改归左簇（$|3-1|=2<|3-7|=4$），分配变为 $\{1,2,3\}$ 与 $\{9,10,11\}$，更新得 $2$ 与 $10$。第三轮不动，**同一个坏初值多绕一轮后恢复**。

再构造试图困住它的初值 $\mu_1=10$、$\mu_2=11$。第一轮：分配得 $\{1,2,3,9,10\}$ 与 $\{11\}$，更新得 $\mu_1=5$、$\mu_2=11$。第二轮：样本 9 改归右簇（$|9-11|=2<|9-5|=4$），更新得 $2$ 与 $10$。第三轮不动，仍收敛到 $J=4$。

K-Means 在这组间隔分明的数据上怎么都收敛；**真正的局部最优陷阱出现在簇间有重叠时**。这组演算的教益：初值敏感性是概率性风险，并不必然酿成事故，但 $k$-means++ 把风险压到可忽略。

> **面试视角**：聚类的高频入口是“K-Means 为什么必收敛、为什么只到局部最优”，标准答案是两步各自下降 $J$（式 (11.1)）加初值敏感性，能顺带报出 $k$-means++ 即为完整。第二问常考“什么数据 K-Means 必失败”，答非凸形状与密度不均（图 2-16），并给出 DBSCAN 或 GMM 的替换理由。能主动点破“K-Means 是硬归属的 EM”，通常就是把背列表与懂机制区分开的信号。

## 11.8 小结

四类方法各占一个假设象限：K-Means 假设凸球（EM 的硬归属特例）、GMM 假设高斯椭球（完整 EM 的软归属）、DBSCAN 假设密度连通（形状自由但怕密度不均）、层次法以链接准则换取多分辨率。它们共同的上游是距离与相似度（定义 11.1）：度量选错，后面对假设的一切修补都是徒劳。

下游连接：GMM 的责任 $\gamma$ 与第 12 节 EM 的隐变量语言无缝衔接；聚类的“用户分群”输出是第三卷增长篇圈人策略的原料。

## 参考文献

1. 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.
2. MacQueen J. Some methods for classification and analysis of multivariate observations[C]//Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability. Berkeley: University of California Press, 1967: 281-297.
3. Dempster A P, Laird N M, Rubin D B. Maximum likelihood from incomplete data via the EM algorithm[J]. Journal of the Royal Statistical Society: Series B, 1977, 39(1): 1-38.
4. Ester M, Kriegel H P, Sander J, et al. A density-based algorithm for discovering clusters in large spatial databases with noise[C]//Proceedings of the 2nd International Conference on Knowledge Discovery and Data Mining. Portland: AAAI Press, 1996: 226-231.
5. Arthur D, Vassilvitskii S. k-means++: The advantages of careful seeding[C]//Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms. Philadelphia: SIAM, 2007: 1027-1035.
6. Hastie T, Tibshirani R, Friedman J. The Elements of Statistical Learning: Data Mining, Inference, and Prediction[M]. 2nd ed. New York: Springer, 2009.
