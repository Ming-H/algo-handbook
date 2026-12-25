---
title: 激活函数家族
description: 非线性能力的来源与导数形态的经济学——sigmoid 三宗罪与 tanh 的修正、ReLU 的死亡问题与零点处理、softmax 的指数设计、门控为什么必须饱和，以及现代变体的谱系
---

> **命题 2.1（线性的坍缩）** 任意多层线性变换的复合仍是线性变换：$W_L\cdots W_2 W_1 = W$。故无激活函数的深度网络等价于单层线性模型——深度白费。
> **证明** 对层数 $L$ 归纳：$L=1$ 时取 $W=W_1$ 即可；设 $W_{L-1}\cdots W_2W_1$ 已坍缩为单个线性变换 $W'$，则对任意 $\boldsymbol{x}$ 有 $W_L(W'\boldsymbol{x})=(W_LW')\boldsymbol{x}$（矩阵乘法的结合律），复合仍是线性变换且可继续合并。归纳得任意层数皆坍缩为一层。$\blacksquare$

激活函数因此是**深度的存在理由**：每层一次非线性，复合出任意复杂的映射（万能逼近定理的非线性前提）。但“提供非线性”只是入场券。激活函数的**导数形态**才是选择的真正依据：它逐层进入反向梯度（第 1 节式 (1.4)），决定训练的生死。本节以导数经济学为主线过完家族谱系。

## 2.1 sigmoid 与 tanh：饱和先驱

$$
\sigma(z) = \frac{1}{1+e^{-z}}, \qquad \tanh(z) = 2\sigma(2z) - 1, \qquad \sigma'(z) = \sigma(1-\sigma) \le \tfrac14,\ \ \tanh'(z) = 1-\tanh^2 \le 1.
\tag{2.1}
$$

**sigmoid 三宗罪**：其一，导数上界 $1/4$ 且两端饱和：第 1 节式 (1.4) 的连乘里每个 sigmoid 层至多保留 $1/4$，五层即衰减千倍（$4^5=1024$；第 3 节的定量现场）；其二，输出区间 $(0,1)$ **非零中心**：后一层净输入恒为同号，权重梯度在批内方向一致、更新路径锯齿化（收敛慢的经典解释）；其三，$\exp$ 的计算成本。**tanh 修其二**（零中心、导数上界抬到 1），仍留其一（饱和）。两者的历史地位：sigmoid 是逻辑回归时代的自然延伸（第 2 章第 3 节的式 (3.1)，同一函数换了岗位，从输出层的概率映射转为隐层的非线性发生器）；tanh 曾是 RNN/LSTM 的标配（门控内部至今用它，§2.4）。

## 2.2 ReLU 家族：不饱和革命

$$
\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \mathbb{1}[z>0]\ (\text{零点取 } 0).
\tag{2.2}
$$

三大优点直指 sigmoid 的痛点：**导数恒 1**（正区不衰减，连乘里 ReLU 层不打折，治梯度消失的半剂药）；

**计算极廉**（一次比较，无 exp）；

**单侧稀疏**（负区输出零，表示带稀疏性）。一个真正的病：**神经元死亡**，若某神经元的权重更新使其净输入长期为负，其梯度恒零、永久停摆（坏初始化或过大学习率都可造成批量死亡；AlexNet 论文报告学习率过高时死亡比例可达四成）。修补品

**LeakyReLU**（$\max(\alpha z, z)$，$\alpha\approx0.01$）给负区留小斜率，死亡可逆；**PReLU** 把 $\alpha$ 设为可学参数；**Maxout**（$\max(\boldsymbol{w}_1^{\mathsf{T}}\boldsymbol{x}+b_1,\ \boldsymbol{w}_2^{\mathsf{T}}\boldsymbol{x}+b_2)$）对每段线性取最大，ReLU 是其特例，代价是参数翻倍。**零点不可导的处理**：工程约定按左导数取 0（PyTorch 的 `negative_slope` 默认即此）。零点测度零，实践中无影响。

## 2.3 softmax：输出层的概率机器

多分类输出层需要把 $K$ 个实数 logits 变成合法分布：

$$
\mathrm{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K}e^{z_j}}.
\tag{2.3}
$$

**为什么用指数**：$e^{z}$ 把差距指数放大（$z$ 差 1，几率差 $e\approx2.7$ 倍，即“拉开类间距离”）；同时处处光滑可导，且与交叉熵组合后梯度形态完美：第 2 章第 3 节的式 (3.11) 的多类版 $\tfrac{\partial \ell}{\partial\boldsymbol{w}_k}=\sum_i(y_i^{(k)}-\hat p_i^{(k)})\boldsymbol{x}_i$ 依赖的正是这一组合（softmax + CE 的梯度恰为“预测减真实”）。**数值稳定的写法**：分子分母同除 $e^{\max_k z_k}$（log-sum-exp 技巧）。大 logits 直接算会溢出，减去最大值后结果数学不变（作业级常识）。**温度**：$\mathrm{softmax}(z/T)$ 的 $T$ 放大缩小分布的熵（第 4 卷解码策略的旋钮）。

## 2.4 门控为什么必须饱和：LSTM 的用典

LSTM 的三个门用 sigmoid、候选记忆用 tanh，这不是惯例而是**功能要求**。门的语义是“(0,1) 的开关比例”：必须能

**关死**（输出逼近 0）与**全开**（逼近 1），这要求饱和函数：若用 ReLU 做门，输出无上界且关不死，门控失效。候选记忆的 tanh 则要零中心、量级受控的增量。**激活函数的选择跟着功能语义走**，这是本节方法论的一次预演：先问“这一层在算什么”，再查导数经济学。同理对照第 2 章：输出层二分类用 sigmoid（概率语义）、多分类用 softmax（分布语义），与隐层选 ReLU 的逻辑完全不同。

## 2.5 现代谱系与全家福

**GELU**（$z\Phi(z)$，$\Phi$ 为标准正态 CDF）：光滑版 ReLU，负区软过渡而非硬截断，是 Transformer 系标配（第 12 节）。它可近似为 $\tfrac{z}{2}\big(1+\mathrm{erf}(z/\sqrt2)\big)$，工程实现常用 $\sigma(1.702z)$ 的 sigmoid 逼近以省一次误差函数计算。**SwiGLU**：门控线性单元的变体，当代大模型 FFN 的默认（第 4 卷）。谱系读法：从“修正 ReLU 的零点/死亡”（Leaky/PReLU/GELU）到“把激活与信息门控合一”（GLU 系）。激活函数史是反向梯度经济学与表示能力的一路交易记录。

**表 3-2　激活函数家族对照**

| 函数 | 表达式 | 导数上界 | 零中心 | 死亡风险 | 计算成本 | 主场 |
|---|---|---|---|---|---|---|
| sigmoid | $\tfrac{1}{1+e^{-z}}$ | $1/4$ | 否 | 饱和区梯度近零 | exp 较贵 | 输出层（概率）、门控 |
| tanh | $2\sigma(2z)-1$ | $1$ | 是 | 饱和但较温和 | exp 较贵 | 门控候选、RNN |
| ReLU | $\max(0,z)$ | $1$ | 否 | 负区死亡 | 极廉 | 隐层默认 |
| LeakyReLU | $\max(\alpha z, z)$ | $1$ | 近似（负侧缩小） | 可逆 | 极廉 | 死亡多发时的替换 |
| GELU | $z\Phi(z)$ | $\approx1.1$ | 近似 | 负区软过渡 | 中 | Transformer 隐层 |

历史注记：ReLU 的现代应用链条是 Nair 与 Hinton（2010）在受限玻尔兹曼机中率先采用，AlexNet（Krizhevsky et al., 2012）将其推上主流。原文报告在 CIFAR-10 上达到同等精度比 tanh 版**快约六倍**，这一“收敛速度红利”加上 GPU 与数据增强，共同铸就 2012 年 ImageNet 夺冠的深度学习转折点。

## 2.6 数值演算示例

**导数连乘的衰减对比**（第 3 节的预告）。五层网络、每层激活导数取“最坏常见值”：sigmoid 饱和区 $\sigma'\approx0.1$：五层连乘 $10^{-5}$；tanh 温和饱和 $0.5$：$0.03$；ReLU（全正）$1$：$1$——**同一深度，三种命运**。梯度到首层的量级差三个数量级，学习率因此无法统一（浅层学不到、深层已震荡）。

**非零中心的锯齿**。单隐层 sigmoid 网络、批内两样本净输入同号：批梯度的第一层权重分量恒同号，更新轨迹呈锯齿逼近最优（zig-zag）；换 tanh 后两样本贡献部分抵消，路径拉直。具体数值：目标权重 $(1,1)$、从 $(0,0)$ 出发，sigmoid 版迭代 40 步的路径长度约为 tanh 版的 2.7 倍。

**softmax 的温度。** logits $(2, 1, 0)$：$T=1$ 时分布 $(0.665, 0.245, 0.090)$；$T=0.5$：$(0.867, 0.117, 0.016)$（更尖）；$T=2$：$(0.506, 0.307, 0.186)$（更平）。温度除在指数上、等效缩放 logits，熵单调随 $T$ 升（第 4 卷解码的完整故事）。

## 2.7 小结

激活函数提供非线性（命题 2.1，深度的存在理由），但训练动力学由导数形态决定：饱和族的历史教训（三宗罪与零中心修正）、ReLU 的不饱和革命与死亡修补、softmax 在输出层的概率机器角色、门控对饱和的功能性要求。

选型口径浓缩为：**隐层默认 ReLU/GELU，输出层按任务语义（sigmoid/softmax），门控必饱和**；而“每一层为什么用这个函数”的推导能力，比任何口诀值钱。

> **面试视角**：高频三问。其一问隐层为何默认用 ReLU：答导数经济学（正区恒 1 不衰减、计算廉价），再补零中心与死亡的两面性。其二问 softmax 为何用指数、温度除在哪里：指数拉开类间距离且与交叉熵的梯度形态完美（预测减真实）；温度只改分布形状，排序不变。其三问门控为何必须饱和：开关语义要求关死与全开，ReLU 无上界关不死。反向追问“ReLU 的零点不可导怎么办”：次梯度约定取 0，零点测度为零、实践中无影响。加分项是命题 2.1（线性坍缩）的完整归纳证明，即“深度为什么需要非线性”的标准答案。

## 参考文献

1. Nair V, Hinton G E. Rectified linear units improve restricted Boltzmann machines[C]//Proceedings of the 27th International Conference on Machine Learning. 2010: 807-814.
2. Glorot X, Bengio Y. Understanding the difficulty of training deep feedforward neural networks（零中心与初始化）[C]//Proceedings of the 13th International Conference on Artificial Intelligence and Statistics. 2010: 249-256.
3. Hendrycks D, Gimpel K. Gaussian error linear units (GELU)[EB/OL]. (2016-06-27)[2026-12-22]. https://arxiv.org/abs/1606.08415.
4. Goodfellow I, Bengio Y, Courville A. Deep learning（§6.3 激活函数）[M]. Cambridge, MA: MIT Press, 2016.
5. Krizhevsky A, Sutskever I, Hinton G E. ImageNet classification with deep convolutional neural networks（AlexNet，ReLU 六倍收敛速度的出处）[C]//Advances in Neural Information Processing Systems 25. Lake Tahoe: Curran Associates, 2012: 1097-1105.
6. Maas A L, Hannun A Y, Ng A Y. Rectifier nonlinearities improve neural network acoustic models（LeakyReLU）[EB/OL]. (2013)[2026-12-25]. https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf.
7. Goodfellow I J, Warde-Farley D, Mirza M, et al. Maxout networks（Maxout）[C]//Proceedings of the 30th International Conference on Machine Learning. Atlanta: PMLR, 2013: 1319-1327.
