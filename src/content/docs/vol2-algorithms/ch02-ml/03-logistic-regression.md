---
title: 逻辑回归
description: 从线性模型做分类的困境出发，经对数几率与指数分布族建立模型，由极大似然导出交叉熵损失，论证梯度性质与凸性，并系统讨论正则化、多分类扩展与工业实践
---

广告系统要为每个候选打出“用户会点击的概率”，垃圾过滤器要给出“这封邮件是垃圾的概率”。而线性模型给出的是实值预测，分类任务需要的是类别归属的概率。

本节处理这一矛盾的经典方案：逻辑回归（logistic regression）。

它是全书出场次数最多的模型之一。作为广义线性模型的代表（第 2 节），它与线性回归共享理论框架。作为极大似然估计的范本（本节 §3.3），它的推导链条是理解“损失函数从何而来”的模板。作为工业高维稀疏场景的常青树（本节 §3.10），它是后续 FM（第 4 节）、因子分解与深度预估模型（第三卷）的构造单元。

本节的阅读路线：§3.1 从“线性模型为何不能直接分类”出发引入模型；§3.2 从指数分布族推导 sigmoid，回答“这个函数从哪来”；§3.3 完成极大似然估计并建立与交叉熵的等价性；§3.4 推导梯度、证明凸性并给出算法；§3.5 是一个可复现的数值演算；§3.6 系统论证均方误差在此的不适用性；§3.7 讨论决策边界的几何；§3.8 与 §3.9 分别处理正则化与多分类扩展；§3.10 总结工业实践中与特征处理相关的结论。

## 3.1 从线性回归到对数几率

### 3.1.1 直接用线性回归做分类的困难

一个自然的想法是：令线性模型 $f(\boldsymbol{x})=\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b$ 的输出直接逼近标签 $y\in\{0,1\}$，以均方误差训练，预测时按 $f(\boldsymbol{x})$ 是否超过 $0.5$ 判类。这一做法存在三个层面的问题。

**其一，输出空间不匹配。** 线性模型的值域是整个实数轴，而概率必须落在 $[0,1]$ 内。判类阈值附近的样本会迫使模型产生远大于 1 或远小于 0 的拟合值，这些值没有概率意义。**其二，噪声假设错误。** 均方误差隐含“标签 = 线性函数 + 高斯噪声”的假设，而二值标签的噪声是伯努利的，方差依赖于均值本身（$p(1-p)$）。高斯假设既不符合分布形态，也带来异方差问题。**其三，没有对判别置信度建模。** 阈值化的 0/1 损失不可微、无法优化，需要一个光滑的代理损失，而代理损失应当作用于概率层面，不能停留在实值层面。

### 3.1.2 单调可微的替代变换

上述困难指向同一个补救方向：在实值输出与概率之间插入一个变换 $g:\mathbb{R}\to(0,1)$，即令 $P(y=1\mid\boldsymbol{x}) = g(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b)$。理想的最优变换是单位阶跃函数（unit-step function），但阶跃不连续、不可微，无法用于梯度优化。于是退而求其次：寻找一个形状接近阶跃、又处处光滑可微的函数。sigmoid 函数（亦称对数几率函数）

$$
\sigma(z) = \frac{1}{1+e^{-z}} \tag{3.1}
$$

正是这样一个“阶跃的光滑替身”：它在 $z=0$ 处取值 $0.5$，两侧以指数速度饱和到 $1$ 与 $0$，且关于点 $(0, 0.5)$ 中心对称。图 2-5 同时画出了它与其导数。导数的钟形与两端的饱和区，是后文讨论梯度性质（§3.6）的关键。

![图 2-5 sigmoid 函数及其导数](./assets/sigmoid.svg)

> **定义 3.1（逻辑回归模型）** 设 $\boldsymbol{x}\in\mathbb{R}^d$，$y\in\{0,1\}$。逻辑回归假设
> $$
> P(y=1\mid\boldsymbol{x}) = \sigma(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b), \qquad P(y=0\mid\boldsymbol{x}) = 1-\sigma(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b),
> $$
> 其中 $\boldsymbol{w}\in\mathbb{R}^d$ 与 $b\in\mathbb{R}$ 为待估参数。

### 3.1.3 对数几率视角

对定义 3.1 做代数变形，能更本质地刻画模型的假设。定义样本作为正例的**几率**（odds）为 $\tfrac{p}{1-p}$，即“发生与不发生的可能性之比”（流行病学中的 Odds Ratio 即基于它）。由式 (3.1) 反解 $z$：因 $\sigma(z)=p$ 等价于 $z=\ln\tfrac{p}{1-p}$，故模型假设可以等价写成

$$
\ln\frac{P(y=1\mid\boldsymbol{x})}{P(y=0\mid\boldsymbol{x})} \;=\; \boldsymbol{w}^{\mathsf{T}}\boldsymbol{x} + b. \tag{3.2}
$$

即：**输出空间的对数几率（log odds，亦称 logit）是输入的线性函数**。

这正是西瓜书将 logistic regression 译作“对数几率回归”的原因。

这一视角有三重价值。其一，sigmoid 是“对数几率线性”这一假设的自然结果：$\sigma$ 恰好是 logit 的反函数，无须外挂技巧。其二，它给出参数的解释语言：$\boldsymbol{w}$ 的第 $j$ 个分量表示“其他特征不变时，$x_j$ 每增加一个单位，正例对数几率增加 $w_j$”，模型因此具备良好的可解释性。其三，它直接解释了决策边界的线性（§3.7）。

:::note[术语辨析]
“逻辑回归”是 logistic regression 的通行中译，亦有文献依式 (3.2) 译作“对数几率回归”。名称中的“回归”指其参数以回归分析（极大似然）的方式估计，模型本身用于分类，与笔误无关。
:::

## 3.2 sigmoid 的来历：指数分布族与广义线性模型

§3.1 用“阶跃的光滑替身”为 sigmoid 提供了动机，但光滑的 S 形函数有无穷多（tanh 缩放平移后也是）。本节说明：在比“光滑”更强的合理假设下，sigmoid 是**唯一**被推导出来的选择。

> **定义 3.2（指数分布族）** 若分布 $P(y;\boldsymbol{\theta})$ 可写成
> $$
> P(y;\boldsymbol{\theta}) = b(y)\,\exp\big(\boldsymbol{\eta}^{\mathsf{T}}T(y) - a(\boldsymbol{\eta})\big),
> $$
> 则称其属于指数分布族。其中 $\boldsymbol{\eta}$ 称自然参数（natural parameter），$T(y)$ 为充分统计量，$a(\cdot)$ 为配分函数（保证归一化），$b(y)$ 为基底测度。

**例 3.1（伯努利分布属于指数分布族）** 设 $y\in\{0,1\}$，$P(y;\phi)=\phi^{y}(1-\phi)^{1-y}$。逐步改写：

$$
P(y;\phi) = \exp\big(y\ln\phi + (1-y)\ln(1-\phi)\big) = \exp\Big(y\ln\frac{\phi}{1-\phi} + \ln(1-\phi)\Big). \tag{3.3}
$$

对照定义 3.2：$T(y)=y$，自然参数 $\eta=\ln\tfrac{\phi}{1-\phi}$，$a(\eta)=-\ln(1-\phi)=\ln(1+e^{\eta})$，$b(y)=1$。

广义线性模型（generalized linear model, GLM）在指数分布族之上施加三条假设：

1. 给定 $\boldsymbol{x}$，$y \mid \boldsymbol{x}$ 服从某个指数分布族分布，模型预测其期望 $h(\boldsymbol{x}) = \mathbb{E}[y\mid\boldsymbol{x}]$；
2. 自然参数关于输入线性：$\eta = \boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b$；
3. 各样本独立同分布。

对伯努利情形，$\mathbb{E}[y\mid\boldsymbol{x}]=\phi$，由假设 2 与例 3.1 的 $\eta$ 反解 $\phi$：

$$
\phi = \frac{e^{\eta}}{1+e^{\eta}} = \frac{1}{1+e^{-\eta}} = \frac{1}{1+e^{-(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b)}} = \sigma(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}+b). \tag{3.4}
$$

即：**“输出是伯努利均值 + 自然参数线性”两条假设联合推出 sigmoid**。这个函数不是被挑选的，是被推导的。作为对照，同一框架下：高斯分布 + 恒等链接给出线性回归；泊松分布 + 对数链接给出计数回归（如广告曝光量）；多项分布则给出 §3.9 的 softmax 回归。线性回归与逻辑回归因此同出一门，是同一理论下的两个特例，这一统一视角在构造多任务与多分布损失的第三卷中还会反复出现。

## 3.3 极大似然估计

设训练集 $D=\{(\boldsymbol{x}_i, y_i)\}_{i=1}^{N}$，记 $z_i = \boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b$，$\hat p_i = \sigma(z_i)$。由样本独立同分布（GLM 假设 3），似然函数为

$$
L(\boldsymbol{w}, b) = \prod_{i=1}^{N} \hat p_i^{\,y_i}\,(1-\hat p_i)^{\,1-y_i}. \tag{3.5}
$$

连乘不利于求导与数值稳定，取对数得对数似然

$$
\ell(\boldsymbol{w}, b) = \sum_{i=1}^{N}\Big[ y_i \ln \hat p_i + (1-y_i)\ln(1-\hat p_i) \Big]. \tag{3.6}
$$

**与交叉熵的等价性。** 回忆两点分布交叉熵的定义 $H(y, \hat p) = -\big[y\ln\hat p + (1-y)\ln(1-\hat p)\big]$。对比式 (3.6) 立得

$$
-\ell(\boldsymbol{w}, b) \;=\; \sum_{i=1}^{N} H(y_i, \hat p_i), \tag{3.7}
$$

即**极大化对数似然等价于极小化训练集上的交叉熵损失**。统计视角（似然）与优化视角（损失）在此汇合，背后是通用规律：对指数分布族成员，极大似然总导出对应的交叉熵/散度型损失。

**与 KL 散度的关系。** 进一步，$H(y,\hat p) = H(y) + \mathrm{KL}(y \,\|\, \hat p)$，其中真实分布的熵 $H(y)$ 与模型无关。因此最小化交叉熵等价于最小化“预测分布到真实分布的 KL 散度”：逻辑回归是在用 $\sigma$ 参数化的伯努利分布族中，寻找与经验分布最近的那个（信息投影）。这一解释在第三卷的知识蒸馏（用 KL 蒸馏软标签）中将被再次使用。

## 3.4 求解：梯度、算法与凸性

### 3.4.1 梯度推导

关键的一步是 sigmoid 的导数。对式 (3.1) 求导：

$$
\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = \frac{1}{1+e^{-z}}\cdot\frac{e^{-z}}{1+e^{-z}} = \sigma(z)\big(1-\sigma(z)\big). \tag{3.8}
$$

导数可以用函数自身表达，这是指数分布族“均值—方差联动”（伯努利方差 $\phi(1-\phi)$ 即 $\sigma'\,$）的体现。现在对式 (3.6) 的单个样本项关于 $z$ 求导，分子分母各用一次式 (3.8)：

$$
\frac{\partial}{\partial z}\Big[y\ln\sigma(z) + (1-y)\ln\big(1-\sigma(z)\big)\Big] = y\cdot\frac{\sigma'(z)}{\sigma(z)} + (1-y)\cdot\frac{-\sigma'(z)}{1-\sigma(z)}. \tag{3.9}
$$

代入 $\sigma'(z)=\sigma(1-\sigma)$，两个分式中的 $\sigma$ 与 $(1-\sigma)$ 分别约去：

$$
= y\big(1-\sigma(z)\big) - (1-y)\,\sigma(z) = y - \sigma(z). \tag{3.10}
$$

**sigmoid 的导数在结果中完全消失**——这是式 (3.9) 到 (3.10) 那次约分的核心事件，也是交叉熵优于均方误差的根源（§3.6 将从反面论证）。由链式法则 $\partial z_i/\partial\boldsymbol{w}=\boldsymbol{x}_i$、$\partial z_i/\partial b=1$，得到最终梯度：

$$
\frac{\partial \ell}{\partial \boldsymbol{w}} = \sum_{i=1}^{N}\big(y_i-\hat p_i\big)\,\boldsymbol{x}_i, \qquad \frac{\partial \ell}{\partial b} = \sum_{i=1}^{N}\big(y_i-\hat p_i\big). \tag{3.11}
$$

写成矩阵形式（$\hat{\boldsymbol{p}}=(\hat p_1,\dots,\hat p_N)^{\mathsf{T}}$，$\boldsymbol{X}$ 的第 $i$ 行为 $\boldsymbol{x}_i^{\mathsf{T}}$）：$\nabla_{\boldsymbol{w}}\ell = \boldsymbol{X}^{\mathsf{T}}(\boldsymbol{y}-\hat{\boldsymbol{p}})$。梯度的形态极为简洁：**预测误差乘以特征**。误差为零的样本不产生更新，误差越大的样本驱动力越强。

> **算法 3.1（逻辑回归的梯度下降）**
> 输入：训练集 $D$，学习率 $\eta$，迭代数 $T$。
> 1. 初始化 $\boldsymbol{w}\leftarrow \boldsymbol{0}$，$b\leftarrow 0$。
> 2. **for** $t = 1$ **to** $T$ **do**
> 3. 　 计算预测概率 $\hat p_i = \sigma(\boldsymbol{w}^{\mathsf{T}}\boldsymbol{x}_i + b)$，$i=1,\dots,N$；
> 4. 　 $\boldsymbol{w} \leftarrow \boldsymbol{w} + \eta\,\boldsymbol{X}^{\mathsf{T}}(\boldsymbol{y}-\hat{\boldsymbol{p}})$，$b \leftarrow b + \eta\sum_i (y_i - \hat p_i)$；
> 5. **end for**　返回 $\boldsymbol{w}, b$。

### 3.4.2 凸性

> **命题 3.1** 交叉熵损失 $J(\boldsymbol{w},b) = -\ell(\boldsymbol{w},b)$ 关于 $(\boldsymbol{w},b)$ 是凸函数。
>
> **证明** 由式 (3.10)，单个样本损失关于 $z$ 的二阶导数为 $\tfrac{\partial^2}{\partial z^2}\big[-y\ln\sigma - (1-y)\ln(1-\sigma)\big] = \sigma'(z) = \sigma(z)(1-\sigma(z)) > 0$。而 $z = \boldsymbol{w}^{\mathsf{T}}\boldsymbol{x} + b$ 关于参数是线性的，故由复合函数二阶导法则，Jacobian 与 Hessian 分别为
> $$
> \nabla J_i = (\hat p_i - y_i)\begin{pmatrix}\boldsymbol{x}_i\\ 1\end{pmatrix}, \qquad \boldsymbol{H} = \sum_{i=1}^{N} \hat p_i (1-\hat p_i)\begin{pmatrix}\boldsymbol{x}_i\\ 1\end{pmatrix}\begin{pmatrix}\boldsymbol{x}_i\\ 1\end{pmatrix}^{\!\mathsf{T}}.
> $$
> $\boldsymbol{H}$ 是若干个秩一对称半正定矩阵的非负加权和，故半正定，$J$ 为凸。若样本充满秩（$\boldsymbol{X}$ 列满秩），则 $\boldsymbol{H}$ 正定，$J$ 严格凸、极小点唯一。$\blacksquare$

凸性带来两个直接后果：梯度下降（以及任何一阶方法）收敛到的局部极小即全局极小。牛顿法等二阶方法可以放心使用。

事实上，由于 Hessian 有显式表达，牛顿法在此特别高效，其历史名称是**迭代重加权最小二乘**（IRLS，iteratively reweighted least squares）。牛顿步中的 $\boldsymbol{H}^{-1}\nabla J$ 恰好等价于解一个以 $\hat p_i(1-\hat p_i)$ 为权重的加权最小二乘问题。

IRLS 在样本量中等、特征维数不高时是标准解法。而在工业高维稀疏场景（第三卷），由于牛顿步需要求逆，主流改为随机梯度的一族（含 FTRL 等稀疏化变体，见 §3.10.4）。

## 3.5 数值演算示例

以一个极小的问题完整走一遍算法 3.1，所有数字均可手算复现。取单特征、无截距：$x_1 = 1$（$y_1=1$），$x_2 = 2$（$y_2=0$），学习率 $\eta = 1$，初始 $w^{(0)}=0$。

**第 1 轮。** $z_1 = z_2 = 0$，$\sigma(0)=0.5$。损失 $J = -\ln 0.5 - \ln 0.5 = 2\ln 2 \approx 1.386$。梯度（式 (3.11) 取负号）：

$$
\frac{\partial J}{\partial w} = (\hat p_1 - y_1)x_1 + (\hat p_2 - y_2)x_2 = (0.5-1)\cdot 1 + (0.5-0)\cdot 2 = 0.5,
$$

$$
w^{(1)} = 0 - 1 \times 0.5 = -0.5.
$$

**第 2 轮。** $z_1 = -0.5$，$\hat p_1 = \sigma(-0.5) \approx 0.3775$；$z_2 = -1.0$，$\hat p_2 \approx 0.2689$。

$$
\frac{\partial J}{\partial w} = (0.3775-1)\cdot 1 + 0.2689\cdot 2 = -0.6225 + 0.5378 = -0.0847, \qquad w^{(2)} = -0.5 + 0.0847 = -0.4153.
$$

前两轮汇总成表：

**表 2-6　梯度下降前两轮的迭代量**

| 轮次 | $w$ | $\hat p_1$ | $\hat p_2$ | $\partial J/\partial w$ | 损失 $J$ |
|---|---|---|---|---|---|
| 0 | 0 | 0.5000 | 0.5000 | +0.5000 | 1.3863 |
| 1 | −0.5 | 0.3775 | 0.2689 | −0.0847 | 1.2873 |
| 2 | −0.4153 | 0.3976 | 0.3035 | +0.0047 | 1.2839 |

继续迭代即得图 2-6 的收敛轨迹。三点观察。**其一**，两个样本在拉锯。正样本（$x=1$）要求 $w$ 变大以抬高 $\hat p_1$，负样本（$x=2$）要求 $w$ 变小，且 $x_2$ 的特征值更大、力臂更长，收敛点 $w^*\approx-0.420$ 是两种力量的平衡（可用 $\partial J/\partial w=0$ 的隐式方程 $\sigma(w)=1-2\sigma(2w)$ 验证）。**其二**，梯度从 $0.5$ 衰减到 $-0.085$，第三轮再收进 $0.005$ 以内，收敛呈先快后慢的典型形态。**其三**，$x_2=2$ 对梯度的贡献被特征值放大，这解释了为何实践中要先做特征标准化：量纲大的特征会主导更新方向（本例若 $x_2=2000$，第一步就会把 $w$ 打到 $-1000$ 而震荡）。

![图 2-6 数值演算示例：梯度下降的迭代轨迹](./assets/gd-trajectory.svg)

## 3.6 损失函数之辨：为什么不用均方误差

一个必须回答的问题：既然目标是拟合概率 $\hat p\in(0,1)$，为什么不用形式上更直接的均方误差 $J_{\text{mse}} = \tfrac{1}{2}\sum_i(\hat p_i - y_i)^2$？答案分三层，一层比一层本质。

**第一层（概率视角）：噪声假设不符。** §3.1.1 已述，均方误差是高斯噪声下极大似然的产物。标签是伯努利的，正确的似然给出交叉熵（式 (3.7)）。用 MSE 相当于给二值观测强行配上高斯似然。

**第二层（优化视角）：梯度被导数因子压制。** 对 $J_{\text{mse}}$ 关于参数求导，链式法则经过 $\sigma$ 时无法像式 (3.10) 那样约分：

$$
\frac{\partial J_{\text{mse}}}{\partial \boldsymbol{w}} = \sum_i (\hat p_i - y_i)\,\hat p_i (1-\hat p_i)\,\boldsymbol{x}_i. \tag{3.12}
$$

与式 (3.11) 相比多出的因子 $\hat p_i(1-\hat p_i) = \sigma'(z_i)$ 恰是图 2-5 中的钟形曲线：当预测接近 0 或 1（无论对错）时它趋于零。

于是发生教科书式的病态——**预测以高置信度犯错（$\hat p\to 1$ 而 $y=0$）时，损失很大，梯度却趋于零**，参数几乎停止更新，训练陷入学习停滞。

图 2-7(b) 直观展示了两个损失关于 $z$ 的梯度幅值：交叉熵的梯度随错误程度线性增大，均方误差的梯度在高置信区坍缩为零，橙色区域即被浪费的“纠错驱动力”。

![图 2-7 交叉熵与均方误差的损失及梯度对比](./assets/ce-vs-mse.svg)

**第三层（几何视角）：非凸。** MSE 经 $\sigma$ 复合后，损失关于 $\boldsymbol{w}$ 不再是凸函数，根源是 $\sigma$ 的弯曲使 Hessian 可能为负。交叉熵则恰好借式 (3.10) 的约分维持了凸性（命题 3.1）。同一现象的两种说法：交叉熵损失“抵消”了 sigmoid 的非线性曲率，使优化问题与线性回归一样良好。

三层合起来的结论：MSE 在这里既非正确的似然，又算不上好的优化目标，更谈不上凸性，三层没有一层站得住。

## 3.7 决策边界的几何

模型的判断规则是 $\hat p \gtrless 0.5$，而 $\sigma(z)=0.5 \iff z=0$，故决策边界为超平面

$$
\{\boldsymbol{x} : \boldsymbol{w}^{\mathsf{T}}\boldsymbol{x} + b = 0\}. \tag{3.13}
$$

图 2-8 给出二维情形的完整图景：背景色为 $P(y=1\mid\boldsymbol{x})$ 的等高带，黑色直线是 $P=0.5$ 的决策边界。

三个几何事实值得记下。**其一**，$\boldsymbol{w}$ 是决策超平面的法向量（边界方程的系数），样本沿 $\boldsymbol{w}$ 方向投影的距离即为 $|z|$，故“离边界越远、置信越高”。**其二**，全部等概率面 $\{z = c\}$ 是与边界平行的超平面族，概率从 0 到 1 沿法向单调过渡，sigmoid 把线性分值单调映射为概率，不改变等高面的几何。**其三**，边界只依赖 $\boldsymbol{w}$ 的方向与 $b$，而输出概率还依赖 $\|\boldsymbol{w}\|$（缩放 $\boldsymbol{w}$ 使同一超平面上的概率过渡变陡或变缓）。

这是“同一决策边界、不同置信校准”的一个直观来源，与第三卷讨论的模型校准问题相关。

![图 2-8 逻辑回归的概率输出与线性决策边界](./assets/decision-boundary.svg)

线性边界是能力上限，也是透明性的来源。模型无法表达弯曲的类间边界，除非特征先被非线性化。这正是 §3.10.1 的特征离散化与交叉在工业界流行的主要原因，也是核方法（第 6 节 SVM）与深度模型各自的出发点。

## 3.8 正则化

当特征维数接近或超过样本量、或特征间存在强共线时，式 (3.11) 的无约束极小会过拟合或系数不稳定（Hessian 病态）。标准做法是在损失上附加参数范数惩罚：

$$
J_{\lambda}(\boldsymbol{w}, b) = -\ell(\boldsymbol{w}, b) + \lambda\, R(\boldsymbol{w}), \qquad R(\boldsymbol{w}) = \begin{cases} \|\boldsymbol{w}\|_1, & \text{L1（Lasso 型），}\\[2pt] \tfrac{1}{2}\|\boldsymbol{w}\|_2^2, & \text{L2（Ridge 型）.}\end{cases} \tag{3.14}
$$

L1 的稀疏化与自动特征筛选、L2 的整体收缩与共线性稳定，两者的行为差异由本卷“正则化”一节从解空间几何、次梯度与贝叶斯先验三个角度系统展开。此处仅指出与极大似然的衔接：**带正则的估计等价于极大后验（MAP）估计**。

以 L2 为例，对参数施加独立高斯先验 $w_j \sim \mathcal{N}(0, 1/\lambda)$，则对数后验为 $\ln P(\boldsymbol{w}\mid D) = \ell(\boldsymbol{w}) - \tfrac{\lambda}{2}\|\boldsymbol{w}\|_2^2 + \text{const}$，极大化它正是极小化式 (3.14) 的 L2 形态。Laplace 先验同理给出 L1。

至此，第 2 章损失函数一节“结构风险 = 经验风险 + 先验”的论断在具体模型上落了地。

工业点击率预估中，L1 系（含 FTRL-Proximal 等在线变体）尤其受重视：高维稀疏特征下，L1 让海量无效特征的权重精确为零，模型体积与线上内存占用随之大幅下降（§3.10.4）。

## 3.9 多分类扩展：softmax 回归

$K$ 分类下，GLM 框架把伯努利换成多项分布，自然链接给出 softmax 模型：

$$
P(y = k \mid \boldsymbol{x}) = \frac{\exp(\boldsymbol{w}_k^{\mathsf{T}}\boldsymbol{x} + b_k)}{\sum_{j=1}^{K}\exp(\boldsymbol{w}_j^{\mathsf{T}}\boldsymbol{x} + b_j)}, \qquad k = 1, \dots, K. \tag{3.15}
$$

分子分母同除一项可验证两点。其一，$K=2$ 时式 (3.15) 与逻辑回归等价，两参数向量之差扮演 $\boldsymbol{w}$。其二，softmax 同样满足“对数几率线性”：任意两类的对数几率 $\ln\frac{P(y=k\mid\boldsymbol{x})}{P(y=j\mid\boldsymbol{x})} = (\boldsymbol{w}_k-\boldsymbol{w}_j)^{\mathsf{T}}\boldsymbol{x} + (b_k-b_j)$ 是线性的，边界仍是超平面。

其极大似然同样导出交叉熵（多项版），梯度同样优雅：$\partial \ell/\partial\boldsymbol{w}_k = \sum_i (y_i^{(k)} - \hat p_i^{(k)})\boldsymbol{x}_i$，其中 $y^{(k)}$ 为 one-hot 指示，**“误差乘特征”的形态逐字保留**。

softmax 输出经指数放大后归一化，兼具“拉大差距”与“处处可导”两性质，它将在神经网络的输出层（第三卷）与多目标融合打分中反复出场。

## 3.10 工程实践注记

逻辑回归是工业高维稀疏场景（广告点击率预估、风控评分、搜索排序的浅层时代）服役最久的模型之一。以下结论来自大规模系统的长期实践，其价值不随深度模型普及而衰减：它们中的一大半同样适用于深度预估模型的特征层。

#### 3.10.1 特征离散化

连续特征经分桶转为类别特征、再 one-hot 编码，是应用最广的手段。

其收益可归纳为四条：（i）稀疏表示使内积运算与存储代价低，且天然适配 L1 正则；（ii）分桶对异常值与分布漂移鲁棒，特征落入哪个桶比其精确取值更稳定；（iii）离散特征便于做交叉组合（“年龄段 × 类目”），为线性模型引入非线性，等价于手工构造的稀疏指示特征；（iv）每个桶的权重独立可学，形成分段常数型的非线性映射。

需要强调其代价：离散化是信息有损变换，桶数与边界应以对数似然增益或信息增益确定，并随特征分布漂移定期重估。

#### 3.10.2 共线性

特征间高度相关不影响模型的最优预测（解空间中的预测值不变），但使系数估计不稳定：数据微小扰动即可令权重在相关特征间大幅摆动，可解释性丧失。

诊断用方差膨胀因子（VIF，$\text{VIF}_j = 1/(1-R_j^2)$，$R_j^2$ 为第 $j$ 个特征对其余特征的回归决定系数），经验阈值取 5 或 10。

删除共线特征的主要动机是可解释性与训练效率，预测精度并不因此受益。

#### 3.10.3 权重的绝对值不能直接当特征重要性

两个独立的理由。其一，未标准化时系数量纲依赖特征量纲：同一长度以米或厘米计，系数相差百倍。其二，共线性使权重在相关特征间任意分摊，单看一个系数并无稳定含义。可靠的做法是先标准化并处理共线，或改用扰动类度量，如置换检验（打乱某特征观察性能降幅）。

#### 3.10.4 大规模训练的一笔

亿级样本、千万级稀疏特征下，全批量牛顿类方法不可行，主流是随机梯度一族。

其中 FTRL-Proximal（Follow-The-Regularized-Leader 的近端变体）专为“L1 稀疏 + 在线学习”设计：每轮只更新出现过的特征维度，兼得稀疏性与遗憾界（regret bound）。

其完整讨论超出本节范围，将在第三卷在线学习一节展开。此处只需记住一点：逻辑回归是少数在超大规模下被证明“可在线、可稀疏、可增量”的模型，这是它长寿的工程原因。

:::caution[实践提醒]
线上特征服务与离线训练的特征口径必须逐字段一致（取值时刻、缺失值填充、分桶边界）。逻辑回归时代的经验同样适用于深度模型：特征穿越与口径不一致是“离线涨、线上跌”的第一大肇因，见第三卷线上线下一致性一节。
:::

**表 2-7　逻辑回归三种求解路线的对比**

| 求解路线 | 适用规模 | 要点 |
|---|---|---|
| IRLS（牛顿类，§3.4.2） | 中等样本、低维特征 | 二阶收敛快，需求逆与 Hessian 存储 |
| 梯度下降（算法 3.1） | 任意规模 | 一阶方法，凸性保证收敛到全局最优 |
| FTRL-Proximal（§3.10.4） | 亿级样本、千万级稀疏特征 | 在线更新，L1 下无效特征权重精确为零 |

> **面试视角**：常考的两问。其一，“删除共线特征能否提升精度”，答案是不能，删除的动机在可解释性与训练效率（§3.10.2）。其二，“分类为什么不用均方误差”，按 §3.6 的三层递进作答：似然不符、梯度被压制、非凸。

## 3.11 小结

逻辑回归的世界可以压缩成一条因果链：**伯努利似然 + 自然参数线性（GLM）$\Rightarrow$ sigmoid（式 (3.4)）$\Rightarrow$ 对数几率线性（式 (3.2)）$\Rightarrow$ 极大似然即交叉熵（式 (3.7)）$\Rightarrow$ 梯度中 sigmoid 导数约分消失（式 (3.10)）$\Rightarrow$ 凸性（命题 3.1）与 MSE 的三重失配（§3.6）**。抓住这条链，模型的每个“为什么”都有了出处。向后看，FM 处理它的交叉特征短板，SVM 处理它的边界线性限制，softmax 是它的多类推广，而第三卷的深度预估模型，本质上是在它的骨架上替换了特征变换层。

## 参考文献

1. 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016: 第 3.3 节.
   西瓜书；3.3 节给出“对数几率回归”译名与标准推导。
2. 李航. 统计学习方法[M]. 2版. 北京: 清华大学出版社, 2019: 第 6 章.
   初版 2012 年；以极大似然为主线重建逻辑回归。
3. Friedman J, Hastie T, Tibshirani R. The Elements of Statistical Learning[M]. 2nd ed. New York: Springer, 2009.
   三部曲之一；逻辑回归的凸性与 IRLS 讨论参照。
4. McCullagh P, Nelder J A. Generalized Linear Models[M]. 2nd ed. London: Chapman and Hall, 1989.
   广义线性模型的奠基专著；指数分布族与链接函数的系统论述出处。
5. McMahan H B, et al. Ad click prediction: a view from the trenches[C]//Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2013: 1222-1230.
   Google 广告点击率预估的工程论文；FTRL-Proximal 的出处。
