---
title: 归一化全家桶
description: 批归一化的机制、训推差异的来源与三大作用四大不足、BN/LN/IN/GN 的统计维度对照与 NLP 偏好 LN 的原因、两个不变性，以及 Pre/Post-Norm 的当代演化
---

第 3 节把深度网络的训练不稳归因于连乘，第 4 节在起点（初始化）上做了一次校准；**归一化**把同样的校准做在**每一层的每一次前向**上——不只是起点，而是全程。

批归一化（Batch Normalization, BN）2015 年问世后，“训练深网”从炼丹变成常规操作，其影响力横跨本卷（使大学习率可用、与 batch size 耦合）与第 4 卷（Pre/Post-Norm 与 RMSNorm）。

本节以 BN 为主角（§6.1–§6.3），家族对照收束（§6.4），数值演算（§6.5）。

## 6.1 机制与训推差异

BN 的操作对象是**每个特征维**（通道）：对 mini-batch 内的样本在该维上做标准化，再以可学习参数 $\gamma, \beta$ 复原表达能力：

$$
\hat z = \frac{z - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad \mathrm{BN}(z) = \gamma\,\hat z + \beta, \qquad \mu_B, \sigma_B^2 = \text{batch 内该维统计}.
\tag{6.1}
$$

$\gamma,\beta$ 的存在回答一个必考质疑：“全压成标准正态岂不毁掉层的表达？”**归一化保证输入分布稳定，$\gamma,\beta$ 保证网络可以撤销它**（$\gamma=\sigma,\ \beta=\mu$ 时恢复原分布）；学习的自由度没有被没收。

**训推差异**是 BN 的结构性格：训练用**当前 batch** 的统计（$\mu_B, \sigma_B$ 是随机变量，BN 因此自带噪声）；推理没有 batch 概念，改用训练期以滑动平均积累的**全局统计** $\mu_{\text{run}}, \sigma_{\text{run}}$。两套统计的差异是诸多训推不一致的来源（图 3-6(b)：小 batch 下估计的方差巨大），也是 `model.eval()` 忘记调用的经典事故根源：训练态的模型在推理时还在用 batch 统计，单样本推理直接崩坏。

## 6.2 三大作用

**加速收敛与解放学习率**：每层输入分布稳定后，损失曲面更良态（原论文以内部协变量偏移立论，后续研究对这一解释有争议，稳妥表述是“平滑了损失地形”），可用更大的 $\eta$。**治梯度的双侧温和版**：激活不进饱和区（导数健康）、权重更新幅度受控，是第 3 节手术二的兑现。**隐式正则**：batch 统计的随机性使单样本的输出取决于同 batch 的邻居，类似训练了指数多的子网络（第 15 节过拟合账本上的一笔小收入）。

![图 3-6 批归一化的两张脸](./assets/batchnorm.svg)

## 6.3 四大不足与家族对照

**不足清单**：batch 太小统计失真（图 3-6(b)：batch=4 时某维均值的估计分布极宽，故 BN 在检测/分割等显存受限小 batch 任务上效果崩坏，GN 因此而生）；变长序列无法对齐 batch 统计（RNN 各时间步长度不一）；训推统计差异的结构性别扭；像素级生成任务的效果争议。

**家族的统计维度对照**（表 3-5，谁被平均掉是唯一的区别）：

**表 3-5　归一化家族四成员的统计维度对照**

| 方法 | 统计的聚合维度 | 保留什么 | 主场 |
|---|---|---|---|
| BN | 跨样本（同特征维） | 样本间差异 | CV、大 batch |
| LN | 单样本（跨特征维） | 样本内结构 | NLP/序列、Transformer |
| IN | 单样本（单通道内） | 通道独立风格 | 风格迁移 |
| GN | 单样本（通道分组内） | 组间差异 | 小 batch CV |

**LN 为什么统治 NLP**（必考）：BN 的统计跨样本，变长序列下“同一位置的 batch 统计”无意义；LN 在**单个样本内部**跨特征维归一，与 batch 无关、与序列长度无关（每时间步独立做），恰好匹配序列语义：**保留样本内各特征的相对关系**（时序结构），抹平样本间的绝对量纲。Transformer 的标准配置即 LN（第 12 节；当代大模型进一步演化为 Pre-Norm 与 RMSNorm，后者去掉均值中心化与偏置，只留均方根缩放，计算更廉且在大模型上与 LN 打平，第 4 卷的主题）。

**两个不变性**（加分项）：**权重伸缩不变**：$W\to kW$ 时归一化后输出不变（分母的 $\sigma$ 同比缩放），反向梯度对权重尺度免疫，天然防梯度急剧增长；**数据伸缩不变**：输入整体缩放不改变输出，缓解梯度弥散。两者都源于“分母携带了自身的尺度”。

## 6.4 数值演算示例

**一次 BN 的手算**。某特征维 batch 内四个值 $z = (1, 3, 5, 7)$：$\mu_B = 4$、$\sigma_B^2 = 5$；标准化 $\hat z = (-1.34, -0.45, 0.45, 1.34)$。设学得 $\gamma = \sqrt5,\ \beta = 4$：输出回到 $(1,3,5,7)$——**网络有权复原，但由数据决定是否复原**；训练初期（$z$ 分布乱漂）时归一化生效，后期若稳定分布本身合理，$\gamma,\beta$ 学回原尺度。

**推理时的统计切换**。训练末期 $\mu_{\text{run}} = 3.98$、$\sigma_{\text{run}}^2 = 5.2$（对最后几百个 batch 的滑动平均）；单样本 $z = 5$ 推理：$\hat z = (5-3.98)/\sqrt{5.2} \approx 0.45$，与训练时该样本在 batch 中的标准化值（0.45，恰好近似）一致的前提是分布稳定；分布漂移时两者的偏差即“训推差异”的数值本体。

**GN 的分组演算**。64 通道分 8 组：每组的统计在**单样本的 8 个通道内**计算，与 batch 完全解耦；batch=1 的极端下 BN 已无意义而 GN 照常工作。

## 6.5 小结

归一化把第 4 节的“起点校准”推广为“全程校准”：BN 以 batch 统计稳定分布（代价是训推两套统计与小 batch 脆弱），LN 以样本内统计统治序列（与 batch 解耦），IN/GN 填充风格与小 batch 场景。

$\gamma,\beta$ 的再仿射保证表达自由度不被没收；两个不变性揭示其抗急剧增长的机制本质（分母自带尺度）。

它与 Dropout 的关系（都是正则、但一个注入噪声一个删神经元、方差账不同）在第 15 节合并讨论；Pre/Post-Norm 的当代选择留给 Transformer 一节与第 4 卷。

> **面试视角**：本节是被问频率最高的章内节之一。四连问的标准动线：“BN 为什么有效”（先答机制：稳定分布/平滑地形，再引 Santurkar 2018 对协变量偏移解释的修正，展示对这段叙事换代的了解）、“训推差异从哪来”（batch 统计对滑动平均，`model.eval()` 事故是加分细节）、“为什么 NLP 用 LN”（变长序列下 batch 统计无意义，LN 与 batch 解耦）、“$\gamma,\beta$ 的作用”（再仿射保住撤销归一化的自由度）。手算题即 §6.4 的四值 BN：均值 4、方差 5 的标准化演算，两分钟内完成。

## 参考文献

1. Ioffe S, Szegedy C. Batch normalization: accelerating deep network training by reducing internal covariate shift[C]//Proceedings of the 32nd International Conference on Machine Learning. Lille: PMLR, 2015: 448-456.
2. Ba J L, Kiros J R, Hinton G E. Layer normalization[EB/OL]. (2016-07-21)[2026-12-22]. https://arxiv.org/abs/1607.06450.
3. Wu Y, He K. Group normalization[C]//Proceedings of the European Conference on Computer Vision (ECCV). 2018: 3-19.
4. Santurkar S, Tsipras D, Ilyas A, et al. How does batch normalization help optimization?[C]//Advances in Neural Information Processing Systems 31. 2018: 2483-2493（对协变量偏移解释的修正）.
5. Zhang B, Sennrich R. Root mean square layer normalization（RMSNorm）[C]//Advances in Neural Information Processing Systems 32. Vancouver: Curran Associates, 2019: 12360-12371.
