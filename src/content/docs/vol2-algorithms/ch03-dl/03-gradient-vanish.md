---
title: 梯度消失与急剧增长
description: 连乘效应的定量分析——回传路径上的梯度等于逐层因子之积，因子小于一消失、大于一急剧增长；四类手术（激活、归一化、残差、门控）各自的机制与证据
---

第 1 节式 (1.4) 已经埋下种子：反向梯度逐层经过 $\sigma'$ 与 $W^{\mathsf{T}}$ 的连乘。

本节让它发芽并定量：**连乘的积在层数增长时只有三种命运：收敛到零（消失）、发散到无穷（急剧增长）、或恰好维持**，而深度网络默认处于前两种。

§3.1 给定量刻画与真实模拟证据；§3.2–§3.5 过四类手术（激活函数、归一化、残差连接、门控结构），各自的机制、证据与代价。

## 3.1 连乘的定量

对 $L$ 层网络，首层参数的梯度近似为逐层因子之积：

$$
\frac{\partial L}{\partial \boldsymbol{x}} \approx \prod_{\ell=1}^{L}\underbrace{W_\ell^{\mathsf{T}}\,\mathrm{diag}\big(\sigma'(z_\ell)\big)}_{\text{每层一个因子}}\ \boldsymbol{g}_L.
\tag{3.1}
$$

每个因子的“典型模长”由两部分相乘：权重谱与激活导数。**消失的算术**：sigmoid 导数上界 $1/4$、饱和区常在 $0.1$ 量级，二十层连乘 $0.1^{20}=10^{-20}$，首层梯度在浮点下即为零（图 3-3(a) 红柱：回传二十层，sigmoid 饱和使相对梯度范数衰减五个数量级，而 ReLU 正区保持平稳）。**急剧增长的算术**：权重初始化过大（奇异值大于一）时每层放大若干倍，指数增长溢出为 NaN。训练事故三联征：loss 突然变 NaN、梯度范数骤增、权重出现 NaN。**诊断方法**：逐层打印梯度范数。首层比末层低几个数量级即消失（浅层“学不到”），训练中梯度范数无界增长即急剧增长。

![图 3-3 连乘的两种现场](./assets/grad-vanish.svg)

值得强调的物理图像：消失与急剧增长不是两个病而是一个病的两极——**连乘对“单位因子”的偏离**。治疗目标因此统一为：把每层因子校准到 1 附近。四类手术各自从不同侧面逼近这个目标。

## 3.2 手术一：激活函数（第 2 节的回声）

ReLU 正区导数恒 1，把激活导数这一项从连乘中**约掉一半**。图 3-3(a) 绿柱是其量化证据。边界要诚实：它只治激活侧；权重谱侧的连乘（初始化不当）仍在（下一节的领地），深层 ReLU 网络在 BN 出现前依然难训过十层。

## 3.3 手术二：归一化（第 6 节的预告）

BN 把每层输入强行拉回均值零方差一的区间：激活值离开饱和区（导数回到健康区间），同时约束了有效谱半径。它对消失与急剧增长**双治**，代价是引入批统计的复杂性（第 6 节的完整账目）。

## 3.4 手术三：残差连接

ResNet 的恒等映射改写了层的语义：从 $H(x)$ 变为 $H(x) = F(x) + x$。反向传播经加法分支时

$$
\frac{\partial H}{\partial x} = \frac{\partial F}{\partial x} + \boldsymbol{I}.
\tag{3.2}
$$

**加法的梯度是直通**——$\boldsymbol{I}$ 给梯度一条无衰减高速公路，$\tfrac{\partial F}{\partial x}$ 只是旁路修正；连乘的结构被改写为“若干个（$\boldsymbol{I}+$ 小扰动）之积”，即使每个 $F$ 学得不好，梯度仍近似保真。更深一层的保险：最差情形 $F(x)\to 0$，网络退化为恒等，**加层至少不变坏**，深度成为免费选项。残差因此治的是“深度本身”的病：它出现之前，普通网络过二十层训练误差反升（退化问题，第 8 节的完整叙事），之后千层可训。

## 3.5 手术四：门控（RNN 的对症药）

序列方向上的连乘（同一权重跨时间步复用）使 RNN 的梯度既依赖谱半径又依赖步数，**乘性衰减按时间指数累积**。

LSTM 的细胞状态以加法更新 $c_t = f_t\odot c_{t-1} + i_t\odot\tilde c_t$：遗忘门 $f_t\approx1$ 时梯度经 $c$ 直通（时间上的残差），门控按需调节保留比例。

**梯度裁剪**（gradient clipping）是急剧增长侧的保险丝：范数超阈值整体缩回（RNN 训练标配）。

它不治病，只防当场死亡；与之对照，消失侧没有“裁剪”可剪（没东西可裁），只能靠结构。

四类手术在一张表里对齐（各自的病理侧重、机制与代价）：

**表 3-3　连乘病理的四类手术对照**

| 手术 | 治哪一侧 | 机制 | 代价 |
|---|---|---|---|
| 换激活（ReLU 系） | 消失（激活侧） | 正区导数恒 1，砍掉因子中的衰减项 | 死亡神经元；权重谱侧不管 |
| 归一化（BN/LN） | 双侧 | 分布拉回健康区，约束有效谱半径 | 训推两套统计（BN）、额外参数与计算 |
| 残差连接 | 消失（深度侧） | $\boldsymbol{I}$ 直通项改写连乘结构 | 参数与计算小增；实现细节多 |
| 门控（LSTM 系） | 消失（时间侧） | 加法传送带 + 可学保留率 | 无法并行（第 9 节死穴一） |

历史注记：梯度消失的发现史比深度学习热潮更早。Hochreiter（1991）的硕士论文首次系统分析了递归网络中的误差传播的急剧增长与消失，Bengio 等（1994）给出严格化论证并断言“梯度下降学不到长程依赖”，这两份文献比 LSTM（1997）与 ResNet（2015）分别早六年与二十四年。病理诊断先行、结构药方后至，是深度学习史反复上演的次序。

## 3.6 数值演算示例

**三种初始化的命运**（前向方差，图 3-3(b) 的账目）：二十层全连接、每层方差 1 的输入。sigmoid + 单位方差初始化：每层方差约减半（激活输出挤向 0.5 附近的窄带），二十层后 $2^{-20}\approx10^{-6}$，信号**坍缩**；sigmoid + Xavier 倍率（$2/(n_{in}+n_{out})$ 口径）：方差维持 1 上下，**稳定**；ReLU + Kaiming（$\sqrt{2/n_{in}}$）：稳定（不补偿则同样坍缩）。**急剧增长一瞥**：权重方差取 Xavier 的 4 倍，十层前方差即过 $10^6$（$4^{10}\approx 1.05\times10^6$），float32 溢出 NaN。

**梯度裁剪的一步**。梯度 $\boldsymbol{g}$ 范数 50、阈值 $\tau=5$：缩放系数 $5/50=0.1$，更新用 $\boldsymbol{g}/10$，方向保留、步长压回。注意裁剪改变的是**本步**的步长而非梯度本身的信息；等价于学习率的应急自适应（与第 5 节优化器的自适应原理不同层）。

## 3.7 小结

连乘是反向传播的先天结构，梯度在深度与时间两个维度上指数敏感；四类手术，即换激活（砍一半因子）、归一化（把分布拉回健康区）、残差（给梯度修直达路）、门控（时间维的选择性直通），从四个侧面把连乘校准回单位因子。

诊断习惯（逐层梯度范数、NaN 三联征）与保险丝（裁剪）构成工程兜底。

下一节处理连乘的另一端：**初始时刻**就该把权重放到哪里，才能让第一轮前向/反向都落在健康区间。

> **面试视角**：本节的考法分两级。概念级：“梯度消失与急剧增长是同一病理的两极”（连乘对单位因子的偏离，能这么答的考生不多）；“残差为什么能治消失”（$\partial y/\partial x = \partial F/\partial x + \boldsymbol{I}$，直通项一句话）。工程级：给出症状反推病因。loss 变 NaN 加梯度范数骤增即急剧增长（先裁剪保命再查初始化）；首层梯度比末层低几个数量级即消失（查激活与深度）。追问“为什么裁剪治不了消失”是区分背诵与理解的试金石：没东西可裁，零梯度的缩放仍是零。

## 参考文献

1. Hochreiter S. Untersuchungen zu dynamischen neuronalen Netzen（梯度消失的最早分析）[D]. München: Technische Universität München, 1991.
2. Bengio Y, Simard P, Frasconi P. Learning long-term dependencies with gradient descent is difficult[J]. IEEE Transactions on Neural Networks, 1994, 5(2): 157-166.
3. He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//Proceedings of the 2016 IEEE Conference on Computer Vision and Pattern Recognition. Las Vegas: IEEE, 2016: 770-778.
4. Pascanu R, Mikolov T, Bengio Y. On the difficulty of training recurrent neural networks（梯度裁剪）[C]//Proceedings of the 30th International Conference on Machine Learning. 2013: 1310-1318.
5. Glorot X, Bengio Y. Understanding the difficulty of training deep feedforward neural networks[C]//Proceedings of the 13th International Conference on Artificial Intelligence and Statistics. 2010: 249-256.
