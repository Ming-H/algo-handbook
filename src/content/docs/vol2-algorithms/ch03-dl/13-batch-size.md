---
title: Batch Size 的影响
description: 四个实验趋势、平坦与尖锐极小的泛化差异（真实模拟）、与 BN 的联动、梯度累积的等效性边界，以及 batch-学习率的线性缩放规则
---

batch size 是深度训练里最便宜也最被低估的旋钮：它同时拨动

**梯度噪声**（正则效应）、**吞吐速度**（并行摊薄）与

**BN 统计质量**（第 6 节的耦合）。本节给出实验规律（§13.1）、噪声的泛化学说及真实模拟证据（§13.2）、工程平衡术（§13.3）。

## 13.1 四个趋势

大 batch 化（$B\uparrow$）时可稳定复现的四条经验规律：

**训练损失下降更慢**（同 epoch 数下）；

**最终验证损失偏高**（泛化折扣）；**每 epoch 耗时更少**（并行摊薄固定开销）；**收敛到最优验证损失需要更多 epoch**。前两条是小 batch 的“隐性收益”，后两条是大的“显性收益”，batch 的选择就是这份对账单上的取舍。

## 13.2 泛化学说：噪声把优化轨迹推进宽谷

梯度是随机的（mini-batch 的估计），其方差 $\propto 1/B$，即**小 batch = 大梯度噪声**。学说的核心断言（Keskar et al., 2017）：小噪声使优化器滑进

**尖锐极小**（sharp minima，邻域内损失陡升，对训练-测试分布的微移敏感）；大噪声把轨迹推出窄缝、最终停泊在

**平坦极小**（flat minima，宽谷），对分布扰动鲁棒，泛化更好。图 3-13 是该学说的真实模拟：同一非凸地形、同一初始点，仅改噪声幅度：大噪声轨迹（左）越过窄峰落入宽谷，小噪声（右）陷进第一个窄缝。另一个互补的严格视角（Prince 2023 教材第 9 章的推导）：小批量 SGD 的隐式正则可写为显式惩罚项，附加项正比于**批内梯度方差** $\tfrac{\alpha}{4B}\sum_b\|\partial L_b/\partial\phi - \partial L/\partial\phi\|^2$：优化器天然偏好「各批梯度一致」的解，而这类解恰好泛化更好，方差的账与平坦极小的账在此汇流。

![图 3-13 梯度噪声把小 batch 推进平坦盆地](./assets/batch-flat.svg)

## 13.3 工程平衡术

**吞吐优先**：batch 拉大 + 学习率**线性缩放**（$B\times k$ 则 $\eta\times k$；√缩放亦有文献支持）+ warmup（大学习率的入场保护，第 14 节）。**泛化优先**：小 batch 或“大 batch + 强数据增强”。**显存的第三条路是梯度累积**：$k$ 个小 batch 的梯度攒着一次更新，显存不变拿到 $kB$ 的等效梯度；其等效性边界要说清：**平均后的梯度与真大 batch 逐点相同**（方差同样降为 $1/(kB)$，小 batch 的噪声红利被一并平均掉），不等效的地方在 BN 统计仍按小批计算——治显存不治泛化。**与 BN 的联动**：$B$ 太小统计失真（第 6 节的图 3-6(b)），小 batch 场景换 GN 或跨卡同步 BN（SyncBN 把多卡的 batch 拼起来统计）。

线性缩放规则的最大规模验证是 Goyal 等（2017）的“一小时 ImageNet”：256 卡把 batch 推到 8192、学习率同比放大八倍，配**五个 epoch 的 warmup**（原文的经验法则：warmup 覆盖头几万个样本），ResNet-50 在一小时内训到 76.3% top-1，与 256 batch 基线精度打平。这篇论文同时给出线性缩放的边界：batch 超过万级后验证损失开始爬升，缩放规则失效（噪声红利已被平均殆尽）。

**表 3-11　batch size 的账本**

| 维度 | 大 batch | 小 batch |
|---|---|---|
| 梯度噪声（正则） | 弱（$\propto1/B$） | 强 |
| 泛化（验证损失） | 偏差（尖锐极小风险） | 占优 |
| 吞吐 | 高（并行摊薄） | 低 |
| 收敛所需 epoch | 多 | 少 |
| BN 统计质量 | 好 | 差（有统计下限） |
| 显存压力 | 大（可由梯度累积绕开） | 小 |

## 13.4 数值演算示例

**梯度噪声的定量**：单样本梯度方差 $\sigma^2$，batch $B$ 的平均方差 $\sigma^2/B$；$B$ 从 32 到 1024，噪声标准差缩 $\sqrt{32}\approx5.7$ 倍。**线性缩放的一步**：$B{=}256\to B{=}1024$（4 倍），$\eta\ 0.001\to0.004$；若不配 warmup 直接 $\eta{=}0.004$ 起步，前几十步的震荡幅度约为原来的 4 倍（初始参数差、大步幅在不连续边大跳，第 14 节 warmup 的动机）。**累积梯度的方差账**：$k{=}4$ 累积 $B{=}64$，四个批次的梯度取平均：方差降为单批 $B{=}64$ 的 $1/4$，恰与真 $B{=}256$ 相同（独立批次的平均把方差除以 $kB$）；“等效”在期望与方差两层都成立，真正的边界在 BN 统计仍按 64 计算。

## 13.5 小结

batch size 的一张账本：大者买吞吐（配线性缩放与 warmup）付泛化税；小者得噪声正则付时间税；梯度累积解显存不解噪声；BN 的存在给 batch 划了统计下限。

噪声-平坦极小学说给了“为何小 batch 泛化好”一个可检验的机制图像；下一节的学习率调度则是与 batch 协同的另一半旋钮。

> **面试视角**：“大 batch 为什么泛化差”是主考题：梯度噪声与平坦/尖锐极小的学说（§13.2）答出机制，再补“噪声 $\propto1/B$”的定量即完整。反向题“梯度累积能不能替代大 batch”考等效边界：期望与方差两层等效（治显存），BN 统计与小 batch 噪声红利不等效（不治泛化）。“线性缩放规则及其失效条件”（$B\times k$ 则 $\eta\times k$，配 warmup；万级 batch 后失效）是区分书本与实践的题。场景题“显存不够又想要大 batch 的等效梯度”即梯度累积的标准三行答法。

## 参考文献

1. Keskar N S, Mudigere D, Nocedal J, et al. On large-batch training for deep learning: generalization gap and sharp minima[C]//International Conference on Learning Representations. 2017.
2. Goyal P, Dollár P, Girshick R, et al. Accurate, large minibatch SGD: training ImageNet in 1 hour[EB/OL]. (2017)[2026-12-22]. https://arxiv.org/abs/1706.02677.
3. Smith S L, Kindermans P, Ying C, et al. Don't decay the learning rate, increase the batch size[EB/OL]. (2017)[2026-12-22]. https://arxiv.org/abs/1711.00489.
4. Prince S J D. Understanding deep learning（§9.2 SGD 隐式正则的方差惩罚推导）[M]. Cambridge, MA: MIT Press, 2023.
