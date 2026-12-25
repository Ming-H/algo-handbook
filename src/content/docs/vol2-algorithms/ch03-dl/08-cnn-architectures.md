---
title: 经典 CNN 架构
description: 五代架构史与各自的关键贡献——VGG 的规整化、GoogLeNet 的多分支、ResNet 对退化问题的诊断与恒等映射解法，配 torch 真实训练对照与残差机制的完整论证
---

架构史是一部“**想更深，撞墙，修墙**”的历史。五代经典各自回答一个问题：AlexNet 证明深度可赢（2012，ReLU+Dropout+GPU 三件套开幕）；VGG 论证

**规整的窄核堆叠**（第 7 节的感受野-参数量交易）；GoogLeNet 引入

**宽度多分支**（Inception 与 1×1 瓶颈）；**ResNet 解决退化问题**是本节的主角（§8.1）；EfficientNet 的复合缩放与 ConvNeXt 一笔带过收尾（§8.3）。

## 8.1 退化问题与 ResNet 的诊断

**现象**：实验反复观察到一个反直觉事实：普通网络加深到二十层以上，**训练误差不降反升**。这不是过拟合（过拟合的训练误差应该更低），是**优化失败**：更深的网络竟然更难拟合**训练集**本身。**诊断**：每层卷积+激活都在损耗信息（卷积核参数的随机性、激活的抑制），深层的信息经过多次有损变换后失真，深层模型存在但梯度找不到它（连乘病理在容量维度的表现）。**解法**：让每层学**残差**而非完整映射：

$$
y = F(x) + x, \qquad F(x) \equiv H(x) - x \ \ (\text{期望映射的残差}).
\tag{8.1}
$$

三层论证。**梯度侧**（第 3 节式 (3.2) 的重申）：$\partial y/\partial x = \partial F/\partial x + \boldsymbol{I}$，加法分支给梯度一条无衰减高速路，恒等项把连乘改写为“（$\boldsymbol{I}+$ 小扰动）之积”，Neumann 展开下近似保单位阵。**表达侧**：$F(x)\to 0$ 时退化为恒等——**加层至少不变坏**，深度成为免费选项（图 3-8 的 torch 真实对照：同数据同容量预算，8 层普通网络收敛慢且平台高，残差版快速下探）。**优化侧**：学“对恒等的修正”比学“完整映射”更易，目标靠近零函数时初始化（近零权重）已经离解很近。千层可训自此始。

![图 3-8 深层普通网络 vs 残差网络](./assets/resnet-curves.svg)

## 8.2 演化线速览与瓶颈块

**表 3-7　五代经典 CNN 架构**

| 架构 | 年代 | 关键贡献 | ImageNet top-5 错误率 | 参数量 | 一句话 |
|---|---|---|---|---|---|
| LeNet | 1998 | 卷积+池化+全连接雏形 | — | 60K | 手写数字 |
| AlexNet | 2012 | ReLU+Dropout+GPU+数据增强 | 15.3%（亚军 26.2%） | 60M | 深度时代开幕 |
| VGG | 2014 | 3×3 统一、规整堆叠 | 7.3% | 138M | 窄深优于宽浅 |
| GoogLeNet | 2014 | Inception 多分支、1×1 瓶颈 | 6.7% | 约 5M（AlexNet 的十二分之一） | 宽度多样+省参数 |
| ResNet | 2015 | 残差连接 | 3.57%（多模型集成） | 25.6M（ResNet-50） | 千层可训 |

错误率一列是这条演化线的计分板：三年内 top-5 错误率从 16% 压到 3.6%（越过人类水平约 5% 的常用参照），每一级跳变都对应表中的一行结构创新，**架构史的因果性在这里最直观**。一个流传甚广的细节：AlexNet 论文写输入为 $224\times224$，但按其卷积参数（核 11、步长 4）推算，$224$ 取不到整数输出，真实取值应为 $227\times227$（作者悄悄多填充了三像素）；这个悬案由 CS231n 讲义指出，成了架构论文「参数自洽性」的反面教材。

**瓶颈块**（ResNet-50 起的标准单元）是第 7 节数值演算的结构化：$1\times1$ 降通道 → $3\times3$ 空间卷积 → $1\times1$ 升回，配合恒等分支，参数与计算约省 8 倍而容量更深层更多。CNN 的四大结构性先验在此汇总收口：局部连接、权值共享、池化、多层次结构。

## 8.3 之后与小结

**EfficientNet**：深度/宽度/分辨率三维度按固定比例联合缩放（复合缩放律）；**ConvNeXT**：以 Transformer 时代的设计配方（大核、LN、GELU、倒瓶颈）反哺 CNN，证明卷积骨架未过时；ViT 把注意力搬进视觉（第 4 卷），主干网的故事在“卷积 vs 注意力”的合流中继续。小结：架构史的每一次跃迁都是对一类训练病理的工程解：AlexNet 治梯度消失（ReLU）、VGG 治参数急剧增长（窄核）、ResNet 治退化（恒等通道）；**读懂病理比记住结构重要**，因为病理会在新架构下换装重演（第 4 卷 Transformer 的深预训练同样依赖残差与 Pre-Norm，同一副药换了病人）。

## 8.4 数值演算示例

**感受野核查**（ResNet-18 首个残差块）：两组 $3\times3$（各 $s{=}1$）加池化 $s{=}2$ 后，单块感受野 $3\to5$，等效步长 2，后续每块的感受野增量翻倍，八个块后约 $435$ 像素（远超输入 $224$），正是“深层能看见整图”的算术。**瓶颈块账本**：输入输出 256 通道、中间 64：$1\times1$（$16K$ 参数）+ $3\times3$（$37K$）+ $1\times1$（$16K$）≈ $70K$ 对比直连 $3\times3$ 的 $590K$，省 8.4 倍（第 7 节的数，此处落到结构）。**残差的一步反向**：设 $\partial L/\partial y = g$，则 $\partial L/\partial x = W^{\mathsf{T}}g + g$，即便 $W$ 的贡献衰减为零，**恒等项 $g$ 原样直通**（第 3 节式 (3.2) 的数值化）。

> **面试视角**：退化问题是 ResNet 的灵魂考题：“56 层网络的训练误差为什么比 20 层还高”，答出优化失败、与过拟合无关即抓住要害，再补三层论证（梯度直通、恒等退化下界、残差易学）的任一条。追问“ResNet-50 的一个瓶颈块参数怎么算”即 §8.4 的账本（$70K$ 对 $590K$）。谱系题从表 3-7 出：“为什么 VGG 用 3×3 堆叠”“1×1 在 Inception 里管什么”。开放题“ResNet 之后 CNN 怎么走了”：从复合缩放（EfficientNet）答到 ConvNeXt 的反哺，展示对演化线的整体感。

## 参考文献

1. Krizhevsky A, Sutskever I, Hinton G E. ImageNet classification with deep convolutional neural networks（AlexNet）[C]//Advances in Neural Information Processing Systems 25. Lake Tahoe: Curran Associates, 2012: 1097-1105.
2. Simonyan K, Zisserman A. Very deep convolutional networks for large-scale image recognition（VGG）[C]//International Conference on Learning Representations. 2015.
3. Szegedy C, Liu W, Jia Y, et al. Going deeper with convolutions（GoogLeNet）[C]//Proceedings of the 2015 IEEE Conference on Computer Vision and Pattern Recognition. Boston: IEEE, 2015: 1-9.
4. He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//Proceedings of the 2016 IEEE Conference on Computer Vision and Pattern Recognition. Las Vegas: IEEE, 2016: 770-778.
5. Tan M, Le Q. EfficientNet: rethinking model scaling for convolutional neural networks[C]//Proceedings of the 36th International Conference on Machine Learning. Long Beach: PMLR, 2019: 6105-6114.
6. Liu Z, Mao H, Wu C Y, et al. A ConvNet for the 2020s（ConvNeXt）[C]//Proceedings of the 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition. New Orleans: IEEE, 2022: 11966-11976.
7. Karpathy A. CS231n: convolutional neural networks for visual recognition—course notes（224/227 悬案与 im2col 等工程细节）[EB/OL]. [2026-12-25]. https://cs231n.github.io/convolutional-networks/.
