---
title: 优化器演化
description: 一阶动量管方向、二阶动量管步长——SGD 到 Adam 的演化树与统一更新框架、AdaGrad 的衰减病、Adam 的不收敛争议与泛化账，以及实战组合策略
---

# 5 优化器演化

第 1 节解决了"梯度怎么算"，本节解决"梯度怎么用"。现代优化器的全部多样性可以压进一个**统一更新框架**：在原始梯度之上维护两个指数滑动统计量——一阶动量（方向的惯性）与二阶动量（逐参数的步长），各家优化器只是这两样东西的启用与组合方式不同。§5.1 立框架；§5.2–§5.4 按演化树走（方向改良 → 步长改良 → 合流）；§5.5 讨论 Adam 的两个争议；§5.6 实战。

## 5.1 统一框架与演化树

$$
\boldsymbol{m}_t = \beta_1 \boldsymbol{m}_{t-1} + (1-\beta_1)\boldsymbol{g}_t \quad(\text{一阶动量：梯度方向}), \qquad \boldsymbol{v}_t = \beta_2 \boldsymbol{v}_{t-1} + (1-\beta_2)\boldsymbol{g}_t^{\odot 2} \quad(\text{二阶动量：梯度平方}),
\tag{5.1}
$$

$$
\theta_{t+1} = \theta_t - \eta\, \frac{\boldsymbol{m}_t}{\sqrt{\boldsymbol{v}_t} + \epsilon}.
\tag{5.2}
$$

SGD 是两者都不用（$\boldsymbol{g}_t$ 直连）；Momentum 只用 $\boldsymbol{m}$；AdaGrad/RMSProp 只用 $\boldsymbol{v}$（累加或滑动）；Adam 两者都用并加偏差修正。**读法**：$\boldsymbol{m}$ 是方向的指数加权平均（惯性），$\sqrt{\boldsymbol{v}}$ 逐参数除（频繁大幅更新的参数自动放小步长、冷门参数放大）。分母的物理意义是"该参数的历史梯度 RMS"——步长被校准为无量纲的 $\eta$。

## 5.2 方向改良：Momentum 与 Nesterov

SGD 在病态曲率（峡谷地形）上震荡：梯度垂直于谷底方向大、沿谷方向小，锯齿前进。**Momentum** 以 $\beta_1\approx0.9$ 累积方向——震荡分量在平均中相消（方向反复翻转的分量被 $\beta$ 衰减抵消），稳定分量累积——**惯性过滤了震荡**（图 3-5(a) 蓝：谷底方向迅速推进）。**Nesterov** 先按惯性走半步、在"预计落点"算梯度：前瞻修正使接近最优时惯性不冲过头（习题 3 的二维实验）。

## 5.3 步长改良：AdaGrad → RMSProp

**AdaGrad** 的 $\boldsymbol{v}$ 为**历史梯度平方的无限累加**：稀疏特征（词向量训练的罕见词）受益巨大——梯度稀疏的参数步长自动放大、稠密参数自动收缩。**死穴**：$\boldsymbol{v}$ 单调不减，学习率必然衰减至零，训练后期**提前熄火**（深网普遍受害）。**RMSProp** 把累加改为指数滑动（$\beta_2\approx0.9$）——只看近期梯度，窗外的历史不再压步长；牺牲 AdaGrad 的稀疏收敛保证，换取深度训练的长跑能力。图 3-5(b) 展示自适应族的直插能力：分母逐参数缩放后，峡谷两轴的有效步长被拉平，轨迹近乎直线奔向最优。

![图 3-5 优化器在 Rosenbrock 谷地上的轨迹](./assets/optimizers.svg)

## 5.4 合流：Adam 与 Nadam

Adam = Momentum（$\beta_1$）+ RMSProp（$\beta_2$）+ **偏差修正**。修正的必要性是冷启动的算术：$\boldsymbol{m}_0=\boldsymbol{0}$ 使早期估计 $\boldsymbol{m}_t$ 系统性偏小 $(1-\beta_1^t)$，除以修正因子恢复无偏（$\hat{\boldsymbol{m}}_t = \boldsymbol{m}_t/(1-\beta_1^t)$，$\hat{\boldsymbol{v}}$ 同理）——前几步的步长不至于被统计量未热身而扭曲。默认超参 $\beta_1{=}0.9,\ \beta_2{=}0.999,\ \eta{=}10^{-3}$ 即由此推导逻辑配套。**Nadam** 再叠 Nesterov 前瞻。**AdamW** 修正权重衰减与自适应梯度的耦合（解耦权重衰减，第 4 卷大模型训练的标配）。

## 5.5 Adam 的两个争议

**其一，不收敛争议**：$\boldsymbol{v}$ 是滑动窗口统计，数据分布突变（长尾稀疏特征的间歇性出现）时窗口内 $\boldsymbol{v}$ 骤变，有效学习率非单调震荡——训练后期可能振荡不收敛（Reddi et al., 2018 给出反例并提出 AMSGrad 的 $\boldsymbol{v}$ 单调化修补；实践更常用的是 $\beta_2$ 调小、eps 调大或直接 AdamW）。**其二，泛化账**：大批量场景下 Adam 常收敛到**尖锐极小值**，测试表现逊于 SGD 的平坦解（第 13 节 batch size 的主题）——视觉分类竞赛的长跑冠军至今常是 SGD+Momentum。两笔账合起来的选型见 §5.6。

## 5.6 实战与数值演算

**选型决策表**：默认起步 Adam/AdamW（收敛快、对学习率宽容——工程时间最贵）；追极致泛化且数据大（视觉）→ SGD+Momentum 配学习率调度；**两段式**（Adam 前期 + SGD 后期）兼顾启动与终点，切换时机看 SGD 等效步长稳定；稀疏场景（词向量时代）AdaGrad 仍有地位。

**数值演算**（逐参数步长的手感）：某参数三轮梯度 $(1.0, 1.0, 1.0)$（稳定方向），另一参数 $(0.01, 0, 0)$（稀疏）。RMSProp $\beta_2=0.9$ 下第三轮的 $v$：前者 $\approx0.9\times0.9+0.1\times1\approx0.91$，步长系数 $\approx1/\sqrt{0.91}\approx1.05$（基本不动）；后者 $v\approx0.9^2\times10^{-4}\approx8\times10^{-5}$，步长系数 $\approx1/\sqrt{8\times10^{-5}}\approx112$——**稀疏参数的有效步长放大百倍**，稀疏特征因此"每次出现都被重点补课"。Momentum 的对照演算：梯度方向每步翻转（$\pm1$ 交替）时 $\boldsymbol{m}$ 收敛到 $\tfrac{1-\beta}{1+\beta}\approx0.052$（$\beta_1=0.9$）——震荡分量被压缩近二十倍，方向滤波的定量版本（习题 2）。

**调参纪律**：学习率是第一优先级（第 14 节的主题）；$\beta$ 族默认值基本不动；eps 只在半精度或梯度极小时调大。**数据充分 shuffle**——自适应步长依赖"梯度统计的平稳性"，特征集中出现（未打散）会让 $\boldsymbol{v}$ 局部失真、方向被带偏。

## 5.7 小结

优化器的演化树是"方向惯性 × 逐参数步长"的排列组合：Momentum 治震荡、AdaGrad/RMSProp 治步长失衡、Adam 合流并修偏差、AdamW 解耦衰减。二阶方法（牛顿、L-BFGS）因 Hessian 的 $O(d^2)$ 存储与 $O(d^3)$ 求解在百万参数下出局——**深度学习的主流停在"一阶 + 动量"**，这不是精度妥协而是规模现实。下一节把镜头拉回网络内部：归一化层从"每层输入的分布"这个侧面继续治训练不稳。

## 习题

1. 推导式 (5.1) 的指数滑动平均等价于 $\sum_k (1-\beta)\beta^k \boldsymbol{g}_{t-k}$ 的加权形式，并计算其**有效窗口长度** $\approx 1/(1-\beta)$（$\beta=0.9$ 对应约 10 步、$0.999$ 对应约 1000 步）。
2. 完成 §5.6 的两组演算：交替梯度下 Momentum 稳态幅度 $\tfrac{1-\beta}{1+\beta}$ 的推导；RMSProp 稀疏参数步长放大倍数随稀疏度的曲线。
3. 在 Rosenbrock 与一个狭长二次碗上复现图 3-5，加入 Nesterov 与 AMSGrad 两条轨迹，解释各自与 Momentum/Adam 的差异点。
4. 证明 Adam 偏差修正的必要性（$\mathbb{E}[\boldsymbol{m}_t]$ 在零初始化下为 $(1-\beta_1^t)\mathbb{E}[\boldsymbol{g}]$），并演示关闭修正后前 20 步的实际步长被压低的程度。
5. 复现"Adam 不收敛"的最小反例（构造间歇出现的巨大梯度特征），对比 AMSGrad 与"调大 eps"两种修补的效果。
6. 实践题：同一 CNN 分别以 SGD+Momentum、Adam、AdamW 训练（各配合理想学习率），对比收敛速度、最终测试精度与训练后期 loss 的稳定性三张账，给出你的选型结论与适用边界。

## 参考文献

1. Duchi, J., Hazan, E., Singer, Y. Adaptive Subgradient Methods (AdaGrad). JMLR, 2011.
2. Kingma, D., Ba, J. Adam: A Method for Stochastic Optimization. ICLR 2015.
3. Reddi, S., et al. On the Convergence of Adam and Beyond. ICLR 2018.
4. Loshchilov, I., Hutter, F. Decoupled Weight Decay Regularization (AdamW). ICLR 2019.
