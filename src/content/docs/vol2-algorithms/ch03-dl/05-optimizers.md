---
title: 优化器演化
description: 一阶动量管方向、二阶动量管步长——SGD 到 Adam 的演化树与统一更新框架、AdaGrad 的衰减病、Adam 的不收敛争议与泛化账，以及实战组合策略
---

第 1 节解决了“梯度怎么算”，本节解决“梯度怎么用”。现代优化器的全部多样性可以压进一个**统一更新框架**：在原始梯度之上维护两个指数滑动统计量——一阶动量（方向的惯性）与二阶动量（逐参数的步长），各家优化器只是这两样东西的启用与组合方式不同。§5.1 立框架；§5.2–§5.4 按演化树走（方向改良 → 步长改良 → 合流）；§5.5 讨论 Adam 的两个争议；§5.6 实战。

## 5.1 统一框架与演化树

$$
\boldsymbol{m}_t = \beta_1 \boldsymbol{m}_{t-1} + (1-\beta_1)\boldsymbol{g}_t \quad(\text{一阶动量：梯度方向}), \qquad \boldsymbol{v}_t = \beta_2 \boldsymbol{v}_{t-1} + (1-\beta_2)\boldsymbol{g}_t^{\odot 2} \quad(\text{二阶动量：梯度平方}),
\tag{5.1}
$$

$$
\theta_{t+1} = \theta_t - \eta\, \frac{\boldsymbol{m}_t}{\sqrt{\boldsymbol{v}_t} + \epsilon}.
\tag{5.2}
$$

SGD 是两者都不用（$\boldsymbol{g}_t$ 直连）；Momentum 只用 $\boldsymbol{m}$；AdaGrad/RMSProp 只用 $\boldsymbol{v}$（累加或滑动）；Adam 两者都用并加偏差修正。

**读法**：$\boldsymbol{m}$ 是方向的指数加权平均（惯性），$\sqrt{\boldsymbol{v}}$ 逐参数除（频繁大幅更新的参数自动放小步长、冷门参数放大）。

分母的物理意义是“该参数的历史梯度 RMS”，步长被校准为无量纲的 $\eta$。

## 5.2 方向改良：Momentum 与 Nesterov

SGD 在病态曲率（峡谷地形）上震荡：梯度垂直于谷底方向大、沿谷方向小，锯齿前进。

**Momentum** 以 $\beta_1\approx0.9$ 累积方向：震荡分量在平均中相消（方向反复翻转的分量被 $\beta$ 衰减抵消），稳定分量累积，**惯性过滤了震荡**（图 3-5(a) 蓝：谷底方向迅速推进）。

**Nesterov** 先按惯性走半步、在“预计落点”算梯度：前瞻修正使接近最优时惯性不冲过头。

## 5.3 步长改良：AdaGrad → RMSProp

**AdaGrad** 的 $\boldsymbol{v}$ 为**历史梯度平方的无限累加**：稀疏特征（词向量训练的罕见词）受益巨大：梯度稀疏的参数步长自动放大、稠密参数自动收缩。**死穴**：$\boldsymbol{v}$ 单调不减，学习率必然衰减至零，训练后期**提前熄火**（深网普遍受害）。**RMSProp** 把累加改为指数滑动（$\beta_2\approx0.9$），只看近期梯度，窗外的历史不再压步长；牺牲 AdaGrad 的稀疏收敛保证，换取深度训练的长跑能力。图 3-5(b) 展示自适应族的直插能力：分母逐参数缩放后，峡谷两轴的有效步长被拉平，轨迹近乎直线奔向最优。

![图 3-5 优化器在 Rosenbrock 谷地上的轨迹](./assets/optimizers.svg)

## 5.4 合流：Adam 与 Nadam

Adam = Momentum（$\beta_1$）+ RMSProp（$\beta_2$）+ **偏差修正**。修正的必要性是冷启动的算术：$\boldsymbol{m}_0=\boldsymbol{0}$ 使早期估计 $\boldsymbol{m}_t$ 系统性偏小 $(1-\beta_1^t)$，除以修正因子恢复无偏（$\hat{\boldsymbol{m}}_t = \boldsymbol{m}_t/(1-\beta_1^t)$，$\hat{\boldsymbol{v}}$ 同理），前几步的步长不至于被统计量未热身而扭曲。默认超参 $\beta_1{=}0.9,\ \beta_2{=}0.999,\ \eta{=}10^{-3}$ 即由此推导逻辑配套。**Nadam** 再叠 Nesterov 前瞻。**AdamW** 修正权重衰减与自适应梯度的耦合，耦合病的机制值得展开一句：把权重衰减实现为损失里的 L2 罚（$\tfrac{\lambda}{2}\|\theta\|^2$ 加进梯度），罚项梯度 $\lambda\theta$ 会随其他梯度一起被 $\sqrt{\boldsymbol{v}}$ 除，历史梯度大的参数（正被频繁更新者）得到的正则反而**被削弱**，权重衰减的强度变得逐参数不均；解耦做法（Loshchilov & Hutter 2019）把衰减从梯度里拿出来、在参数更新时直接乘 $(1-\eta\lambda)$，各参数受到等强度的收缩（权重衰减本身的原始出处更早：Hanson 与 Pratt 1988；它与 L2 罚仅在 SGD 下等价，自适应优化器下必须解耦）。一行对比：**L2 罚是进梯度的软惩罚（会被自适应除法稀释），解耦衰减是出梯度的硬收缩（不被稀释）**，第 4 卷大模型训练的标配自此换成 AdamW。

## 5.5 Adam 的两个争议

**其一，不收敛争议**：$\boldsymbol{v}$ 是滑动窗口统计，数据分布突变（长尾稀疏特征的间歇性出现）时窗口内 $\boldsymbol{v}$ 骤变，有效学习率非单调震荡，训练后期可能振荡不收敛（Reddi et al., 2018 给出反例并提出 AMSGrad 的 $\boldsymbol{v}$ 单调化修补；实践更常用的是 $\beta_2$ 调小、eps 调大或直接 AdamW）。**其二，泛化账**：大批量场景下 Adam 常收敛到**尖锐极小值**，测试表现逊于 SGD 的平坦解（第 13 节 batch size 的主题）。附一个优化地形的经典论证（Dauphin et al., 2014）：局部极小要求 Hessian 的 $n$ 个特征值全部为正，概率如抛硬币般是 $2^{-n}$，高维参数空间里**鞍点数量级地多于局部极小**，训练的真正障碍是鞍点与病态曲率（这解释了为什么实践中「卡在局部最优」的诊断十有八九是错的）。视觉分类竞赛的长跑冠军至今常是 SGD+Momentum。两笔账合起来的选型见 §5.6。

## 5.6 实战与数值演算

演化树收进一张表（哪个优化器开哪个开关）：

**表 3-4　优化器演化树：统一框架下的开关配置**

| 优化器 | 一阶动量 $\boldsymbol{m}$ | 二阶动量 $\boldsymbol{v}$ | $\boldsymbol{v}$ 的记忆 | 特色机制 | 主场 |
|---|---|---|---|---|---|
| SGD | — | — | — | 原始梯度直连 | 大数据视觉、极致泛化 |
| Momentum | ✓（$\beta_1{=}0.9$） | — | — | 惯性滤震荡 | 峡谷地形 |
| Nesterov | ✓（前瞻半步） | — | — | 落点处取梯度 | 接近最优时防冲过头 |
| AdaGrad | — | ✓（无限累加） | 全历史 | 稀疏步长放大 | 稀疏特征（词向量时代） |
| RMSProp | — | ✓（指数滑动） | 近期窗口 | 深度训练长跑 | 半成品（被 Adam 吸收） |
| Adam | ✓（含修正） | ✓（含修正） | 近期窗口 | 偏差修正 | 默认起步 |
| AdamW | ✓ | ✓ | 近期窗口 | **解耦**权重衰减 | 大模型训练标配 |

**选型决策表**：默认起步 Adam/AdamW（收敛快、对学习率宽容，工程时间最贵）；追极致泛化且数据大（视觉）→ SGD+Momentum 配学习率调度；**两段式**（Adam 前期 + SGD 后期）兼顾启动与终点，切换时机看 SGD 等效步长稳定；稀疏场景（词向量时代）AdaGrad 仍有地位。

**数值演算**（逐参数步长的手感）：某参数三轮梯度 $(1.0, 1.0, 1.0)$（稳定方向），另一参数 $(0.01, 0, 0)$（稀疏）。RMSProp $\beta_2=0.9$ 下：前者的 $v$ 自 0 单调爬向稳态 1（$0.1\to0.19\to0.27\to\cdots$），步长系数 $\approx1$，基本不动；后者的 $v$ 三轮后 $\approx0.9^2\times10^{-5}\approx8.1\times10^{-6}$，步长系数 $\approx1/\sqrt{8.1\times10^{-6}}\approx350$，**稀疏参数的有效步长放大数百倍**，稀疏特征因此“每次出现都被重点补课”。Momentum 的对照演算：梯度方向每步翻转（$\pm1$ 交替）时 $\boldsymbol{m}$ 收敛到 $\tfrac{1-\beta}{1+\beta}\approx0.052$（$\beta_1=0.9$），震荡分量被压缩近二十倍，方向滤波的定量版本。

**调参纪律**：学习率是第一优先级（第 14 节的主题）；$\beta$ 族默认值基本不动；eps 只在半精度或梯度极小时调大。**数据充分 shuffle**：自适应步长依赖“梯度统计的平稳性”，特征集中出现（未打散）会让 $\boldsymbol{v}$ 局部失真、方向被带偏。

## 5.7 小结

优化器的演化树是“方向惯性 × 逐参数步长”的排列组合：Momentum 治震荡、AdaGrad/RMSProp 治步长失衡、Adam 合流并修偏差、AdamW 解耦衰减。

二阶方法（牛顿、L-BFGS）因 Hessian 的 $O(d^2)$ 存储与 $O(d^3)$ 求解在百万参数下出局——**深度学习的主流停在“一阶 + 动量”**，这不是精度妥协而是规模现实。

历史注记：这条演化树的各个节点跨越半个世纪：动量法的收敛分析出自 Polyak（1964），Nesterov 加速出自其 1983 年的凸优化专著（两者的理论最优性由 Nesterov 1983 与其后的一系列工作确立，深度学习只是搬运工）；AdaGrad 由 Duchi 等在 2011 年的在线学习语境提出；RMSProp 从未正式发表，只存在于 Hinton 的 Coursera 讲义第六讲（Tieleman & Hinton, 2012），却是被引用最广的“讲义算法”；Adam（Kingma & Ba, 2015）把三条线合流，其后争议（§5.5）与修补（AMSGrad、AdamW）构成当代优化器研究的主体。

下一节把镜头拉回网络内部：归一化层从“每层输入的分布”这个侧面继续治训练不稳。

> **面试视角**：两道高频题。其一“Adam 的偏差修正在修什么”：零初始化的 $\boldsymbol{m}_0$ 使早期估计系统性偏小 $(1-\beta_1^t)$，写出除以修正因子的式子即完整。其二“AdamW 与 Adam 加 L2 的区别”：进梯度的软惩罚会被 $\sqrt{\boldsymbol{v}}$ 逐参数稀释、出梯度的硬收缩等强度作用于每个参数（§5.4 的一行对比）。场景级追问：“为什么视觉竞赛老手仍用 SGD+Momentum”，答泛化账（尖锐/平坦极小），能引用 Reddi 2018 的不收敛反例是加分项。手推题是本节数值演算的变体：给三轮梯度算 $\boldsymbol{m}$、$\boldsymbol{v}$ 与更新量，考统一框架的掌握。

## 参考文献

1. Duchi J, Hazan E, Singer Y. Adaptive subgradient methods for online learning and stochastic optimization（AdaGrad）[J]. Journal of Machine Learning Research, 2011, 12: 2121-2159.
2. Kingma D P, Ba J. Adam: a method for stochastic optimization[C]//International Conference on Learning Representations. 2015.
3. Reddi S J, Kale S, Kumar S. On the convergence of Adam and beyond[C]//International Conference on Learning Representations. 2018.
4. Loshchilov I, Hutter F. Decoupled weight decay regularization（AdamW）[C]//International Conference on Learning Representations. 2019.
5. Tieleman T, Hinton G. Lecture 6.5—RMSProp: divide the gradient by a running average of its recent magnitude（RMSProp 的唯一出处：Coursera 讲义）[EB/OL]. (2012)[2026-12-25]. https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf.
6. Polyak B T. Some methods of speeding up the convergence of iteration methods（动量法）[J]. USSR Computational Mathematics and Mathematical Physics, 1964, 4(5): 1-17.
7. Dauphin Y N, Pascanu R, Gulcehre C, et al. Identifying and attacking the saddle point problem in high-dimensional non-convex optimization（鞍点主导论）[C]//Advances in Neural Information Processing Systems 27. Montreal: Curran Associates, 2014: 2933-2941.
8. Hanson S J, Pratt L Y. Comparing biases for minimal network construction with back-propagation（权重衰减的原始出处）[C]//Advances in Neural Information Processing Systems 1. Denver: Morgan Kaufmann, 1988: 177-185.
