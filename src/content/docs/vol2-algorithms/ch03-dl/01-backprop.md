---
title: 反向传播
description: 前向计算图的记录与逆序回放——链式法则的两种形态、矩阵形式的维度对齐自查、两层网络的白板推导，以及自动微分与数值微分的成本对比
---

第 2 章的所有模型要么有闭式解（线性回归、Ridge），要么损失结构简单到梯度一行可写（逻辑回归，见第 2 章第 3 节的式 (3.11)）。

深度网络打破这两重便利：参数百万级、复合函数数十层，**求梯度本身成为工程问题**。

反向传播（backpropagation）是这个问题的解：它不是新的优化算法，而是**高效计算梯度的算法**，与梯度下降组合（一管算、一管用）构成深度学习的发动机。

本节自计算图起（§1.1），推链式法则的标量与矩阵两形态（§1.2），白板走通两层网络（§1.3），再论自动微分的机制与成本（§1.4–§1.5）。

## 1.1 计算图与两阶段

任何前向计算都可拆成一张有向无环图：节点是运算（加、乘、激活、损失），边是张量流动。

训练的两阶段即这张图的两种遍历：**前向**按拓扑序执行并记下每个节点的输出（这些中间值是反向的原料，即内存开销的来源，第 17 节激活检查点的伏笔）；**反向**按逆拓扑序对每个节点做两件事：把上游传回的梯度经本节点**局部导数**变换后继续下传。

框架（PyTorch 的 autograd、JAX）做的事因此极其朴素：**记录前向图，逆序回放求导**：所谓“自动微分”，机械而精确。

历史注记：逆向模式的数学内核早于深度学习十余年。Linnainmaa（1970）的硕士论文已给出逆向模式自动微分的高效实现，Werbos（1974）将其引入神经网络训练，Rumelhart、Hinton 与 Williams（1986）以 Nature 论文使其广为人知并得名 backpropagation。深度学习的“第一次复兴”（八十年代末的连接主义浪潮）正是由这根杠杆撬动。

## 1.2 链式法则的两种形态

**标量形态**：$L = L(f(g(x)))$ 时

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial f}\cdot\frac{\partial f}{\partial g}\cdot\frac{\partial g}{\partial x}.
\tag{1.1}
$$

**向量/矩阵形态**：设某层映射 $\boldsymbol{z} = W\boldsymbol{a}$（$\boldsymbol{z}\in\mathbb{R}^{m},\ \boldsymbol{a}\in\mathbb{R}^{n},\ W\in\mathbb{R}^{m\times n}$），上游回传 $\boldsymbol{g}_{\boldsymbol{z}} = \tfrac{\partial L}{\partial\boldsymbol{z}}$，则

$$
\frac{\partial L}{\partial W} = \boldsymbol{g}_{\boldsymbol{z}}\,\boldsymbol{a}^{\mathsf{T}}, \qquad \frac{\partial L}{\partial \boldsymbol{a}} = W^{\mathsf{T}}\boldsymbol{g}_{\boldsymbol{z}}.
\tag{1.2}
$$

两式各有一个立刻可用的自查：**维度对齐**。$\partial L/\partial W$ 必须与 $W$ 同形（$m\times n$）。$\boldsymbol{g}_{\boldsymbol{z}}\,(m\times1)$ 乘 $\boldsymbol{a}^{\mathsf{T}}\ (1\times n)$ 恰为 $m\times n$ ✓；$\partial L/\partial\boldsymbol{a}$ 与 $\boldsymbol{a}$ 同形（$n$）。$W^{\mathsf{T}}\,(n\times m)$ 乘 $\boldsymbol{g}_{\boldsymbol{z}}\ (m\times1)$ 得 $n$ ✓。**白板推导时逐步标注 shape，写不出对齐的形状即推错**，这是比重新检查数学更快的排错器。一个便利记法：权重梯度是“输出梯度外积输入”、输入梯度是“权重转置乘输出梯度”。矩阵求导的绝大多数实务场景被这两句覆盖。

## 1.3 两层网络的白板推导

设两层网络（隐层激活 $\sigma$、输出层线性、平方损失、单样本）：

$$
\boldsymbol{h} = \sigma(W_1\boldsymbol{x}), \qquad \hat y = \boldsymbol{w}_2^{\mathsf{T}}\boldsymbol{h}, \qquad L = \tfrac12(y - \hat y)^2.
\tag{1.3}
$$

**反向逐层**（记 $\delta \equiv \tfrac{\partial L}{\partial\hat y} = \hat y - y$）：

输出层到隐层：$\tfrac{\partial L}{\partial\boldsymbol{w}_2} = \delta\,\boldsymbol{h}$（式 (1.2) 第一式的一维特例）；$\tfrac{\partial L}{\partial\boldsymbol{h}} = \boldsymbol{w}_2\,\delta$。

隐层到输入（经激活，链式乘 $\sigma'$）：记 $\boldsymbol{g}_h = \boldsymbol{w}_2\delta$（隐层输出的梯度），则隐层**净输入**（预激活，pre-activation，教材标准记法）的梯度

$$
\boldsymbol{g}_{z_1} = \boldsymbol{g}_h \odot \sigma'(W_1\boldsymbol{x}),
\tag{1.4}
$$

（$\odot$ 为逐元素乘，即激活函数的雅可比是对角阵的书写方式），最后由式 (1.2)：$\tfrac{\partial L}{\partial W_1} = \boldsymbol{g}_{z_1}\boldsymbol{x}^{\mathsf{T}}$，$\tfrac{\partial L}{\partial\boldsymbol{x}} = W_1^{\mathsf{T}}\boldsymbol{g}_{z_1}$。

**这五行就是全部深度学习梯度的原型**。更深的网络只是把“经激活乘导数、经线性乘转置”交替更多次。两个结构性观察埋在此处待后文收割：其一，式 (1.4) 中的 $\sigma'$ 与后续层的 $W^{\mathsf{T}}$ 将**连乘**——梯度消失/急剧增长的种子（第 3 节）；其二，$\delta\boldsymbol{h}$、$\boldsymbol{g}_{z_1}\boldsymbol{x}^{\mathsf{T}}$ 都是**外积**：小批量下对外积取平均即批梯度，权重更新是“误差与激活的相关”，Hebbian 学习的古老回声。

## 1.4 为什么不用数值微分

对每个参数以中心差分 $\tfrac{L(w+\varepsilon) - L(w-\varepsilon)}{2\varepsilon}$ 估计梯度，实现十行、不依赖任何推导。

**成本否决它**：百万参数意味着百万次前向（每次 $O(n)$ 层计算），而反向传播**一次反向**就得到全部参数的梯度，总代价约两次前向。

这个“一次反向拿全梯度”的性质是深度学习可行的前提，值得知道其根源：链式法则把 $\tfrac{\partial L}{\partial\theta_j}$ 共享的中间量（各节点的输出梯度）全部复用，这是动态规划思想在求导上的实例化。

**梯度检查**（gradient check）是数值微分的正确用途而非替代：以双精度中心差分核对自动微分的少数随机参数（相对误差 $<10^{-7}$ 量级），是自实现算子时的标准单测。误差取相对口径（除以梯度范数，绝对误差受量纲干扰）、避开 ReLU 零点、用 float64：三条实操纪律。相对误差的读数阶梯（CS231n 的经验口径）：高于 $10^{-2}$ 大概率有错；$10^{-2}\sim10^{-4}$ 之间需要不安；低于 $10^{-7}$ 放心；夹在中间且存在 ReLU 这类扭点（kink）时可接受。

## 1.5 自动微分的定位

三种求导技术的区别用一张表立清：

**表 3-1　三种求导技术对照**

| 技术 | 原理 | 单次全梯度成本 | 定位 |
|---|---|---|---|
| 数值微分 | 差分近似 $\tfrac{f(w+\varepsilon)-f(w-\varepsilon)}{2\varepsilon}$ | $O(P)$ 次前向（$P$ 为参数量） | 梯度检查、自实现算子的单测 |
| 符号微分 | 表达式整体化简后代值 | 公式随复合层数膨胀 | 计算机代数系统的领地 |
| 自动微分 | 对**原子运算**符号求导、对**具体数值**做计算 | 一次反向，约两次前向 | 深度学习框架的核心 |

自动微分是数值与符号的合体：框架的算子库（加减乘除、矩阵乘、激活、softmax……）各自带局部导数实现，任意图的组合求导即反向传播的机械执行。想看清这层“机械”到什么程度，Karpathy 的 micrograd 是最好的教具：百行级的标量自动微分引擎（另附约五十行的神经网络库），足以从零训练一个小型多层感知机；其单元测试直接以 PyTorch 为梯度参照逐位比对（§1.4 的梯度检查在教具层的应用）。反向传播由此被证明没有任何超出现代微分学的魔法，深度学习框架的门槛在工程实现。

工程后果两条。**算子即边界**：自写 CUDA 算子必须同时写其 backward（局部梯度写错是自家事故的头号来源，梯度检查为此而设）；**非计算图操作会断链**：对张量做 `.numpy()` 再操作、原地修改，都会让 autograd 失去记录（PyTorch 的 detach/in-place 语义陷阱）。

## 1.6 数值演算示例

单样本两层网络手算全梯度：$W_1 = \begin{pmatrix}0.5 & -0.3\\ -0.2 & 0.4\end{pmatrix}$，$\boldsymbol{x}=(1,2)^{\mathsf{T}}$，$\boldsymbol{w}_2=(1,-1)^{\mathsf{T}}$，$y=1$，$\sigma=\mathrm{sigmoid}$。

**前向**：净输入 $W_1\boldsymbol{x} = (0.5-0.6,\ -0.2+0.8)^{\mathsf{T}} = (-0.1,\ 0.6)^{\mathsf{T}}$；$\boldsymbol{h} = (\sigma(-0.1), \sigma(0.6))^{\mathsf{T}} \approx (0.475,\ 0.646)^{\mathsf{T}}$；$\hat y = 0.475 - 0.646 = -0.171$；$L = \tfrac12(1+0.171)^2 \approx 0.685$。

**反向**：$\delta = \hat y - y = -1.171$。输出层：$\tfrac{\partial L}{\partial\boldsymbol{w}_2} = \delta\boldsymbol{h} \approx (-0.556,\ -0.756)^{\mathsf{T}}$；$\boldsymbol{g}_h = \boldsymbol{w}_2\delta = (1,-1)^{\mathsf{T}}\times(-1.171) = (-1.171,\ 1.171)^{\mathsf{T}}$。激活导数：$\sigma'(-0.1) \approx 0.475\times0.525 = 0.2494$；$\sigma'(0.6)\approx 0.646\times0.354 = 0.2287$。净输入梯度 $\boldsymbol{g}_{z_1} = (-1.171\times0.2494,\ 1.171\times0.2287)^{\mathsf{T}} \approx (-0.292,\ 0.268)^{\mathsf{T}}$。权重梯度（外积）：

$$
\frac{\partial L}{\partial W_1} = \boldsymbol{g}_{z_1}\boldsymbol{x}^{\mathsf{T}} = \begin{pmatrix}-0.292\times1 & -0.292\times2\\ 0.268\times1 & 0.268\times2\end{pmatrix} = \begin{pmatrix}-0.292 & -0.584\\ 0.268 & 0.536\end{pmatrix}.
$$

**梯度检查**（以 $W_{1,11}=0.5$ 为例，$\varepsilon=10^{-4}$）：$L(0.5+\varepsilon)$ 与 $L(0.5-\varepsilon)$ 前向各算一遍，中心差分应 $\approx -0.292$（float64 下吻合到 $10^{-8}$ 量级）。

## 1.7 小结

反向传播 = 计算图记录 + 逆序链式回放；矩阵形态的两句口诀（输出梯度外积输入、权重转置乘输出梯度）加维度对齐自查，覆盖实务的绝大多数推导；一次反向取全梯度的效率来自中间梯度的复用（动态规划本质）。

式 (1.4) 埋下的连乘种子在下一节发芽（激活函数导数的形态决定梯度命运），而更广的后果是：**整个深度学习的训练循环 = 前向（记图）+ 反向（取梯度）+ 优化器（用梯度）**——第三件套是第 5 节的主角。

> **面试视角**：白板推导是本节的终极考题：手推两层网络的全部梯度（§1.3 的五行流程），逐步标注 shape 是不挂科的纪律。追问常落在三处：为什么反向传播比数值微分快（一次反向对百万次前向，中间梯度复用的动态规划本质）、$\partial L/\partial W$ 的形状是什么（与 $W$ 同形，维度对齐自查）、自动微分与数值/符号微分的边界（表 3-1 的三行）。更深的一问：“反向传播在计算图有环时会怎样”。答案是拓扑序不存在，框架会在构建阶段直接报错，顺带考察对有向无环前提的理解。

## 参考文献

1. Rumelhart D E, Hinton G E, Williams R J. Learning representations by back-propagating errors[J]. Nature, 1986, 323(6088): 533-536.
2. Baydin A G, Pearlmutter B A, Radul A A, et al. Automatic differentiation in machine learning: a survey[J]. Journal of Machine Learning Research, 2018, 18(153): 1-43.
3. Goodfellow I, Bengio Y, Courville A. Deep learning（§6.5 反向传播）[M]. Cambridge, MA: MIT Press, 2016.
4. Paszke A, Gross S, Chintala S, et al. Automatic differentiation in PyTorch[C]//NIPS 2017 Autodiff Workshop. 2017.
5. Karpathy A. micrograd: a tiny scalar-valued autograd engine and a neural net library on top of it[EB/OL]. [2026-12-25]. https://github.com/karpathy/micrograd.
6. Schmidhuber J. Deep learning in neural networks: an overview（§5.3 考据 Linnainmaa 1970 与 Werbos 1974 的优先权）[J]. Neural Networks, 2015, 61: 85-117.
