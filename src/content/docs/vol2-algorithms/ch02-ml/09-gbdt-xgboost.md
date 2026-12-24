---
title: GBDT 与 XGBoost
description: 从加法模型与前向分步出发，完成 XGBoost 目标函数的二阶泰勒展开、叶子最优解与分裂增益的推导，论述稀疏感知与系统设计——提升方法的现代形态
---

广告点击率预估中，第一棵回归树给出的分数仍有系统性偏差：一部分样本被高估，另一部分被低估。梯度提升决策树（GBDT）的做法是再训练一棵树，专门拟合当前损失的负梯度方向，把已有的系统性错误补掉一部分，如此迭代数百轮。这就是提升方法（boosting）的核心：从一串弱学习器出发，通过逐轮纠错组合成强学习器。

XGBoost 在 GBDT 之上完成两件事：把第 $t$ 轮的目标函数做**二阶泰勒展开**，使任意可导损失共享同一套解析框架；把**正则化写进目标函数**，使剪枝内化为分裂决策的一部分。本节自加法模型的框架起（§9.1），完成全部推导（§9.2–§9.5），随后论述稀疏感知与系统设计（§9.6、§9.7）。两代方法的差异将在推导中自然显现。

## 9.1 加法模型与前向分步

设模型为 $M$ 棵回归树的加法组合

$$
\hat{y}_i = \sum_{m=1}^{M} f_m(\boldsymbol{x}_i), \qquad f_m \in \mathcal{F},
\tag{9.1}
$$

其中 $\mathcal{F}$ 为回归树空间（即第 7 节的 CART）。直接优化全体 $\{f_m\}$ 的组合空间不可行，**前向分步**（forward stagewise additive modeling）将其贪心化：固定已有的 $t-1$ 棵树，每轮只解一棵新树

$$
f_t = \arg\min_{f\in\mathcal{F}}\ \sum_{i=1}^{N} l\big(y_i,\ \hat{y}_i^{(t-1)} + f(\boldsymbol{x}_i)\big) + \Omega(f),
\tag{9.2}
$$

$l$ 为可微凸损失（回归 MSE、分类交叉熵），$\Omega$ 为复杂度正则。GBDT 对式 (9.2) 的处理是“以负梯度近似残差目标、按第 7 节的回归树准则构建树”；XGBoost 则对它做完整的解析处理；这一步是两代方法的分水岭，但两者共享同一副加法模型骨架。

## 9.2 目标函数的二阶泰勒展开

记第 $t$ 轮目标为

$$
\mathcal{L}^{(t)} = \sum_{i=1}^{N} l\big(y_i,\ \hat{y}_i^{(t-1)} + f_t(\boldsymbol{x}_i)\big) + \Omega(f_t).
\tag{9.3}
$$

把 $f_t(\boldsymbol{x}_i)$ 视作对当前预测的小扰动 $\Delta$，在 $\hat{y}_i^{(t-1)}$ 处做二阶泰勒展开：

$$
l\big(y_i, \hat{y}_i^{(t-1)} + f_t(\boldsymbol{x}_i)\big) \approx l\big(y_i, \hat{y}_i^{(t-1)}\big) + g_i f_t(\boldsymbol{x}_i) + \frac{1}{2} h_i f_t^2(\boldsymbol{x}_i),
\tag{9.4}
$$

其中一阶、二阶梯度统计量为

$$
g_i = \frac{\partial\, l(y_i, \hat{y}_i^{(t-1)})}{\partial\, \hat{y}_i^{(t-1)}}, \qquad h_i = \frac{\partial^2\, l(y_i, \hat{y}_i^{(t-1)})}{\partial\,(\hat{y}_i^{(t-1)})^2}.
\tag{9.5}
$$

首项 $l(y_i,\hat y_i^{(t-1)})$ 与 $f_t$ 无关，丢弃后目标化为

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{N}\Big[ g_i f_t(\boldsymbol{x}_i) + \tfrac12 h_i f_t^2(\boldsymbol{x}_i) \Big] + \Omega(f_t).
\tag{9.6}
$$

展开的价值有两点。**统一性**：目标只经 $(g_i, h_i)$ 依赖损失的具体形式，任何二阶可导的损失共享同一套求解代码，接入自定义损失无需改动求解框架。**精度**：二阶展开保留了损失在当前预测点的曲率，比 GBDT 的一阶（负梯度）更贴合；图 2-14(a) 中二阶曲线紧贴真实损失而一阶切线快速偏离，这是数值上更快收敛的来源，也是“更精准定位极值”的几何含义。

![图 2-14 二阶泰勒与正则化的直观](./assets/xgb-taylor.svg)

## 9.3 树的参数化与叶子最优解

把回归树参数化为 $f(\boldsymbol{x}) = w_{q(\boldsymbol{x})}$：结构函数 $q:\mathbb{R}^d\to\{1,\dots,T\}$ 把样本送入 $T$ 个叶子之一，$w\in\mathbb{R}^T$ 为叶权。正则项取

$$
\Omega(f) = \gamma T + \frac12\lambda\sum_{j=1}^{T} w_j^2,
\tag{9.7}
$$

叶子数与权重 L2 范数的联合惩罚。记 $I_j = \{i\mid q(\boldsymbol{x}_i)=j\}$、聚合统计 $G_j = \sum_{i\in I_j}g_i$、$H_j = \sum_{i\in I_j}h_i$，式 (9.6) 按叶子重组：

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T}\Big[ G_j w_j + \tfrac12 (H_j+\lambda) w_j^2 \Big] + \gamma T.
\tag{9.8}
$$

对固定结构 $q$，这是 $T$ 个独立二次函数的和，配方即得解析最优：

> **命题 9.1（叶子最优解与结构打分）** 给定结构 $q$，
> $$
> w_j^{*} = -\frac{G_j}{H_j+\lambda}, \qquad \tilde{\mathcal{L}}^{*}(q) = -\frac12\sum_{j=1}^{T}\frac{G_j^2}{H_j+\lambda} + \gamma T.
> $$
>
> **证明** 结构 $q$ 固定时，各叶的二次式相互独立，可逐叶最小化。对 $w_j$ 配方：$G_jw_j + \tfrac12(H_j+\lambda)w_j^2 = \tfrac12(H_j+\lambda)\big(w_j + \tfrac{G_j}{H_j+\lambda}\big)^2 - \tfrac{G_j^2}{2(H_j+\lambda)}$。完全平方式非负，故在 $w_j^{*}=-\tfrac{G_j}{H_j+\lambda}$ 处该叶取得最小值 $-\tfrac{G_j^2}{2(H_j+\lambda)}$；对 $T$ 个叶子求和再加上 $\gamma T$，即得打分公式。$\blacksquare$

命题 9.1 是 XGBoost 的核心：**$\tilde{\mathcal{L}}^{*}(q)$ 只依赖各叶的 $(G_j, H_j)$ 聚合量，可当作树结构的打分函数**：“选树”从组合急剧增长变成对候选分裂的打分比较。

$w^{*}$ 的形态同样值得读：正则 $\lambda$ 对叶权重做**自适应收缩**（图 2-14(b)），且梯度噪声大的叶子（$H_j$ 小、样本少）被收缩得更狠，即正则化天然偏向保守的小叶输出。

## 9.4 分裂增益与贪心算法

节点分裂为 $L, R$ 后，由命题 9.1 的打分差得**增益**：

$$
\mathrm{Gain} = \frac12\Big[ \frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda} \Big] - \gamma.
\tag{9.9}
$$

读法：前两项为分裂后两子的得分、第三项为不分裂的得分，$\gamma$ 是新增一个叶子的固定成本。

由柯西不等式的推论，$\tfrac{G_L^2}{H_L+\lambda}+\tfrac{G_R^2}{H_R+\lambda} \ge \tfrac{(G_L+G_R)^2}{H_L+H_R+\lambda}$。

**只要左右梯度结构有差异，分裂项必不劣于不分裂；而 $\gamma$、$\lambda$ 把剪枝内化进每一次分裂决策**（增益盖不过入场费就停），这是“正则写进目标”的兑现。

> **算法 9.1（精确贪心分裂）** 对当前叶节点：(a) 对每个特征，将节点内样本按特征值排序后线性扫描，增量维护 $(G_L, H_L)$；(b) 逐候选切分点按式 (9.9) 记录增益；(c) 取最大者分裂。递归至增益 $\le \gamma$ 或达深度限制。

**近似算法**：按特征分位数预提取候选切分（global 一次给定或 local 每次重提），在桶粒度聚合梯度，是大数据集的标准配置。**稀疏感知**：缺失样本不参与遍历，节点为其学一个**默认方向**（分别试丢左丢右取增益大者；训练无缺失而预测遇缺失则默认右）。与第 7 节决策树“概率走所有路”的缺失值方案相对照，此处是学出来的单方向，推理更便宜。

## 9.5 数值演算示例

**梯度的具体形态。** 二分类交叉熵下，$\hat y$ 取对数几率：$l = -\ln\sigma(\hat y)$，则（第 3 节的式 (3.8) 的直接应用）$g = \sigma(\hat y) - y$，$h = \sigma(\hat y)\,(1-\sigma(\hat y))$。设当前 $\hat y = 1.2$、$y=1$：$p = \sigma(1.2)\approx 0.769$，$g \approx -0.231$，$h \approx 0.178$。

**一轮完整生长。** 设某叶含上述样本与另一样本（$\hat y = 0.3$、$y=0$：$p_2=\sigma(0.3)\approx0.574$，$g_2 = 0.574$，$h_2\approx0.245$）。叶聚合 $G = 0.343$、$H = 0.423$；不分裂时叶权 $w^{*} = -0.343/(0.423+1) \approx -0.242$，打分 $-\tfrac12\cdot\tfrac{0.343^2}{1.423}+\gamma\approx -0.0413+\gamma$。若按某特征分裂后两子各含一样本：打分 $-\tfrac12\big(\tfrac{0.231^2}{1.178}+\tfrac{0.574^2}{1.245}\big)+2\gamma\approx -0.1550+2\gamma$，增益 $\approx \tfrac12\big[0.0453+0.2647-0.0827\big]-\gamma\approx 0.114-\gamma$，故 $\gamma < 0.114$ 时分裂被采纳。演算同时显示了**两个样本的对立**：$g$ 异号、$h$ 同量级，分裂把预测该升的与该降的样本分进不同叶子，各自得到方向一致的修正。

## 9.6 系统设计：为什么快

XGBoost 的速度优势主要来自计算与内存访问的组织，而非算法近似。

**列块结构**：每特征预排序一次存为 CSC 块（附梯度索引），此后所有轮次复用；特征块相互独立，**单节点内的分裂搜索可按特征并行**，这是“XGBoost 支持并行”的确切含义（树间、节点间仍串行，提升法的本质使然）。**缓存感知**：预排序打乱了梯度访问顺序，以独立线程预取下一块并合理设块大小，使计算与访存重叠。**核外计算**：数据超内存时块落盘、读写流水线化。代价是内存：预排序+索引约两倍数据量。LightGBM 的直方图路线正是冲此而来（第 10 节）。

## 9.7 正则化手段与 GBDT 对照

式 (9.7) 之外还有多重复杂度控制。**Shrinkage**（每轮叶权整体乘 $\eta\in(0,1]$，为后续的树留出修正空间，即学习率与轮数的经典权衡）。**列采样**（树级、层级、节点级三层可叠加，各取 0.5 时实际保留约 12.5%）。**行采样**（等概率，或按梯度信息加权）。

与经典 GBDT 的系统差异汇总为表 2-13。调参主线：$\lambda$、树深、$\eta$ 构成偏差—方差三角，轮数以早停确定。

**表 2-13　GBDT 与 XGBoost 的对照**

| 维度 | GBDT | XGBoost |
|---|---|---|
| 每轮目标 | 一阶：拟合负梯度 | 二阶：泰勒展开为 $(g_i, h_i)$ |
| 正则化 | 外部手段（树深、采样） | 内建（式 (9.7)），分裂即剪枝 |
| Shrinkage | 需另行设置 | 作为内建超参 $\eta$ |
| 基学习器 | 回归树 | 回归树或线性模型 |
| 列采样 | 经典实现无 | 树级 / 层级 / 节点级 |
| 缺失值 | 需预处理 | 稀疏感知默认方向 |
| 工程 | 逐轮现算 | 预排序块、缓存感知、核外计算 |

## 9.8 小结

XGBoost 把每轮目标做二阶泰勒展开后按叶子重组，一步得到结构打分（命题 9.1）与分裂准则（式 (9.9)），$\gamma$ 与 $\lambda$ 把剪枝内化进分裂；系统侧以预排序块、缓存预取、核外计算组织速度。

“XGBoost 与 GBDT 有何不同”这一常见问题，由此得到展开方式、正则化、系统设计三个层面的推导性回答（表 2-13）。

下一节 LightGBM 针对其内存与候选点代价给出直方图路线。

> **面试视角**：“XGBoost 为什么快、为什么准”是高频双问。答“准”走推导线：二阶泰勒统一损失（式 (9.4)）、叶子最优解与结构打分（命题 9.1）、$\gamma$ 与 $\lambda$ 把剪枝写进分裂增益（式 (9.9)）。答“快”走系统线：列块预排序复用、缓存感知预取、核外计算，并补一句“并行只在单节点的特征之间，树与树之间仍然串行”。能写出式 (9.9) 并解释每一项的来源，比背差异清单更有说服力。

## 参考文献

1. Chen T, Guestrin C. XGBoost: a scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2016: 785-794.
2. Friedman J H. Greedy function approximation: a gradient boosting machine[J]. Annals of Statistics, 2001, 29(5): 1189-1232.
3. 李航. 统计学习方法[M]. 2版. 北京: 清华大学出版社, 2019.
4. Friedman J, Hastie T, Tibshirani R. The elements of statistical learning: data mining, inference, and prediction[M]. 2nd ed. New York: Springer, 2009.
