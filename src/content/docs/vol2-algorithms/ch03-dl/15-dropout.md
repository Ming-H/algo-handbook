---
title: Dropout
description: 训练随机失活、推理全员的完整机制——Inverted 式缩放的期望推导、隐式集成与去共适应双解释、与 BN 的方差冲突、变体谱系与位置参数纪律
---

第 16 节（第 2 章）的正则化作用于**参数**（权重罚），Dropout 作用于**计算路径**：训练时以概率 $p$ 随机失活神经元，推理时全员参与，一次训练获得指数多子网络的隐式集成。本节讲透机制与缩放（§15.1）、两个机制解释（§15.2）、组合纪律（§15.3）。

## 15.1 机制与缩放

训练时每步对激活施加伯努利掩码 $\boldsymbol{m}\sim\mathrm{Bern}(1-p)$（以 $p$ 概率置零）；推理时不掩码。

**期望对齐**是训推一致的核心：失活使下层输入期望缩至 $(1-p)$ 倍，必须在某侧补偿。

**Inverted Dropout**（现代默认）在**训练侧**除以 $(1-p)$，推理侧零改动：

$$
\tilde{\boldsymbol{a}} = \frac{\boldsymbol{m}\odot\boldsymbol{a}}{1-p} \quad(\text{训练}), \qquad \boldsymbol{a}\quad(\text{推理，原样}).
\tag{15.1}
$$

缩放的推导一行：$\mathbb{E}[\boldsymbol{m}\odot\boldsymbol{a}/(1-p)] = (1-p)\boldsymbol{a}/(1-p) = \boldsymbol{a}$：掩码的期望恰为 $1-p$，除回去恢复期望。

旧式（推理侧乘 $1-p$）等价但把代价塞进了部署侧，已被淘汰。

## 15.2 两个解释

**隐式集成**：每步的掩码采样出一张不同的子网络（$n$ 个神经元对应 $2^n$ 张子网），训练相当于对指数多子网做了共享权重的集成，推理的“全员”近似这些子网的平均（第 2 章第 8 节 Bagging 的极限化版本：每个子网只训一步、权重要么一步要么连续共享）。**去共适应**（co-adaptation）：神经元间会形成彼此离不开的脆弱联合（特征 A 只与特征 B 组合时才有效）；随机失活强制每个单元**独立地**提取有用特征：任一搭档随时可能缺席，必须独当一面。两解释分别从“方差”（集成平均）与“表示”（特征独立）立论，互不排斥。

历史注记：Hinton 自述的灵感来自两处：银行柜员的轮换制度（任何一人不在系统照常运转，串谋与单点依赖被制度性打断）与有性繁殖的基因混搭（打破共同适应的基因组合，鲁棒性来自强制重组）；其前身想法见于 Hinton 等（2012）的“防共适应”技术报告，成熟版由 Srivastava 等（2014）定名为 dropout。同一时期 BN（2015）以另一种随机性（batch 统计噪声）入场，两者的竞争关系见 §15.3 的方差账。

## 15.3 组合纪律与变体

**位置与参数**：默认用于 FC 层之后（卷积层现代更多用 DropBlock/DropPath，后者即残差分支的随机跳层，Transformer 训练标配）；$p$ 常取 0.1–0.5，输入层不丢，过大直接不收敛（第 2 章调参动线的回收）；大模型时代的口径更精细，nanoGPT 的默认配置在预训练期取 dropout 0、微调期升到 0.1 以上，大规模数据下模型自身的容量尚未喂饱，正则让位于收敛稳定。**与 BN 的冲突**：两者都改变激活的方差，Dropout 的随机缩放会扰动 BN 的滑动统计（训练时掩码过的分布与推理时全员的分布不一致），先 BN 后 Dropout 的朴素叠法有方差错位问题；常见处方是**二选一**或仔细设计顺序（Position-wise 归一化下的组合需实验定）。**变体谱系**：DropConnect（砍权重不砍神经元）、**DropPath/Stochastic Depth**（整个残差块随机跳过，深层 Transformer/视觉大模型的主力）、DropBlock（卷积的成块失活）。

正则的注入方式至此集齐三种“训练随机性”，对照收进一张表：

**表 3-13　三种训练随机性对照**

| 维度 | 小 batch 噪声 | Dropout | 数据增强 |
|---|---|---|---|
| 随机性来源 | 梯度估计的采样 | 计算路径的掩码 | 输入空间的变换 |
| 作用层面 | 优化轨迹（平坦极小） | 表示（特征独立） | 数据分布（覆盖面） |
| 推理时形态 | 消失（全量梯度） | 消失（全员参与） | 消失（原图预测） |
| 与 BN 的关系 | 统计质量耦合 | 方差冲突 | 无冲突 |
| 典型搭档 | 视觉大模型 | FC 层/Transformer | 图像训练标配 |

## 15.4 数值演算示例

**缩放的手算**：$p=0.5$、某层激活 $(2, 0, 4)$ → 掩码 $(1,0,1)$ 得 $(2,0,4)$ 除 $0.5$ → $(4, 0, 8)$，**存活单元放大一倍**，期望层面下层的输入保持不变；推理直接用 $(2,0,4)$ 两态期望一致。**梯度中的因子**：反向时存活路径的梯度乘 $1/(1-p)=2$，被丢单元的梯度为零，存活的加倍（守恒的直觉）。**子网数**：$n=100$、$p=0.5$：掩码组合数 $2^{100}\approx1.3\times10^{30}$，训练一万步只访问了子网空间的 $10^{-26}$ 比例，**集成的多样性近乎免费且取之不尽**。

## 15.5 小结

Dropout 以路径级随机性换正则：Inverted 缩放保证训推期望一致，隐式集成与去共适应双解释它的收益来源；现代主力变体是残差架构上的 DropPath。它与 BN 的方差账、与 batch 噪声的正则账（第 13 节）共同构成“训练随机性”的三种注入方式——正则的完整图景由此齐备。下一节把全部病理与药方收进一张可执行的排查动线：训练调试。

> **面试视角**：“Dropout 推理时为什么不除 $(1-p)$”：inverted 式把补偿移到训练侧（式 (15.1) 的期望推导），部署侧零改动是现代默认。第二题“两个解释”：隐式集成（指数多子网）与去共适应（特征独立），能双答即到位。“与 BN 为什么不合”：方差错位（掩码分布对全员分布），处方是二选一或精细排序。追问“Transformer 时代 dropout 用在哪”：注意力和 FFN 后（残差 dropout），以及 embedding；DropPath 作为残差架构的变体是加分项。手算题即 §15.4 的三值掩码演算。

## 参考文献

1. Srivastava N, Hinton G, Krizhevsky A, et al. Dropout: a simple way to prevent neural networks from overfitting[J]. Journal of Machine Learning Research, 2014, 15(1): 1929-1958.
2. Hinton G E, Srivastava N, Krizhevsky A, et al. Improving neural networks by preventing co-adaptation of feature detectors[EB/OL]. (2012)[2026-12-22]. https://arxiv.org/abs/1207.0580.
3. Huang G, Sun Y, Liu Z, et al. Deep networks with stochastic depth（DropPath）[C]//Proceedings of the 14th European Conference on Computer Vision. Springer, 2016: 646-661.
4. Li X, Chen S, Hu X, et al. Understanding the disharmony between dropout and batch normalization by variance shift[C]//Advances in Neural Information Processing Systems 32. Red Hook: Curran Associates, 2019.
