---
title: 卷积
description: 局部连接、权值共享与输出尺寸公式——滑窗机制的完整刻画、感受野的逐层累积、1×1/空洞/反卷积/深度可分离四种变体的用途与代价、pooling 的作用清单
---

全连接层处理图像的浪费一目了然：$1000\times1000$ 图像配 $10^6$ 宽的首层全连接，参数达 $10^{12}$，且每个像素与每个神经元相连，**空间结构信息被当成无结构的长向量**。卷积层把图像的两大先验写进结构：

**局部性**（相邻像素强相关、猫耳朵只占局部）与

**平移等变性**（猫耳朵检测器在图的任何角落应是同一个）。参数从万亿掉到千级。本节完整刻画这个机制（§7.1–§7.2）、感受野的累积（§7.3）、四种变体（§7.4）、pooling 与收尾（§7.5–§7.6）。

## 7.1 滑窗机制与三大先验

卷积核 $K\in\mathbb{R}^{k\times k}$（严格说是翻转后滑动，深度学习惯例不翻转、实现为互相关）在输入上滑动（图 3-7(a)），每个位置做加权求和产出输出一格。三大结构性收益：**局部连接**：每个输出只看输入的 $k\times k$ 邻域（先验：局部相关）；**权值共享**：同一组核权重作用于所有位置（先验：模式平移等变；参数从 $O(k^2 \cdot H \cdot W)$ 降为 $O(k^2)$）；**多通道输入时全深度连接、多核输出堆叠通道**（输入 $C_{in}$ 通道时核为 $k\times k\times C_{in}$，$C_{out}$ 个核产出 $C_{out}$ 通道）。**输出尺寸公式**（必背）：

$$
O = \left\lfloor \frac{W - k + 2p}{s} \right\rfloor + 1,
\tag{7.1}
$$

输入宽 $W$、核 $k$、填充 $p$、步长 $s$；padding 的动机即“步长整除不上时补边界”（框架按右/下侧补齐）。多层的复合感受野按式 (7.1) 逐层累积。

![图 3-7 卷积的机制与变体](./assets/conv-mechanism.svg)

## 7.2 参数量的账与“感受野-参数量”交易

单层参数量 $(k\cdot k\cdot C_{in})\cdot C_{out}$（+每核一偏置），与输入尺寸 $H\times W$ **无关**：图像变大不爆参数（全连接做不到）。

图 3-7(b) 把四类卷积放进“感受野-参数量”坐标系：**两层 3×3** 与**一层 5×5** 同感受野（$3+3-1=5$），参数 $18C^2$ 对 $25C^2$，还多过一次非线性，故**窄核堆深优于宽核单层**（VGG 的论证，第 8 节）。

## 7.3 四种特殊卷积

**1×1 卷积**：视野退化为单点，不做空间聚合，只做**通道维的线性混合**（每个位置上一次 $C_{in}\to C_{out}$ 的全连接）。用途：通道降维（先 $1\times1$ 压缩再做昂贵的大核，Inception/ResNet 瓶颈结构的省算力关键）、跨通道信息融合。**空洞卷积**（dilation $r$）：核内间隔采样（等效核尺寸 $k' = k+(k-1)(r-1)$），**不增参数扩感受野**，是分割任务保持分辨率的同时看全局的标配；代价是 gridding 效应（采样网格漏采，多 rate 堆叠缓解）。**反卷积**（转置卷积）：上采样专用，矩阵乘法视角下正卷积乘 $W$、转置卷积乘 $W^{\mathsf{T}}$；**它不是卷积的逆**，只是形状上的反向（把小图变大）；用途：分割解码器、可视化。**深度可分离卷积**：空间（每通道一个 $k\times k$）与通道（一个 $1\times1$）拆开做，参数从 $k^2 C_{in} C_{out}$ 降为 $k^2 C_{in} + C_{in} C_{out}$（$k=3$ 时约 8–9 倍压缩），移动端（MobileNet）的支柱。四件变体各司一职，收进一张表：

**表 3-6　四种特殊卷积变体对照**

| 变体 | 改什么 | 核心收益 | 代价 | 主场 |
|---|---|---|---|---|
| 1×1 卷积 | 不做空间聚合 | 通道维线性混合、瓶颈省算力 | 无空间感受野 | Inception/ResNet 瓶颈 |
| 空洞卷积 | 核内间隔采样 | 不增参数扩感受野、保分辨率 | gridding 效应 | 分割（DeepLab 系） |
| 转置卷积 | 形状反向 | 可学习的上采样 | 棋盘伪影 | 分割解码器 |
| 深度可分离 | 空间与通道拆开 | $k{=}3$ 时参数约省 8–9 倍 | 精度略降 | 移动端（MobileNet） |

三模式（full/same/valid）与池化略过不赘。

历史注记：卷积网络的谱系比深度学习热潮早得多。Fukushima 的 Neocognitron（1980）以“简单细胞/复杂细胞”的层级交替结构首创感受野逐层扩大与平移容忍的设计（受 Hubel 与 Wiesel 的视皮层研究启发），但缺乏端到端训练手段；LeCun 等（1989）把反向传播接上卷积结构，1998 年的 LeNet-5 完成现代卷积网络的全部要素（卷积、池化、全连接、梯度训练）。“生物启发给结构、反向传播给参数”是这条线的准确概括。

## 7.4 Pooling

**作用四条**：降维省算力、扩大（等效）感受野、压缩保留主导响应（max）、平移/旋转小幅不变性。max pooling 是默认（响应的峰值位置小幅移动不改变输出——这正是“不变性”的来源）。现代趋势：**步长卷积替代池化**做下采样（下采样也要可学），分类网末端全局平均池化（GAP）替代大全连接。

## 7.5 数值演算示例

**输出尺寸**：$W=28$（MNIST）、$k=3$、$p=1$、$s=1$：$O = (28-3+2)/1+1 = 28$（same 模式）；$s=2$：$O=\lfloor 27/2\rfloor+1 = 14$。**参数量**：$C_{in}=3,\ C_{out}=64,\ k=3$：$3\cdot3\cdot3\cdot64 = 1728$（+64 偏置），与输入是 $224\times224$ 还是 $1024\times1024$ 无关。**感受野累积**：三层 $3\times3$（$s=1,p=1$）：$3\to5\to7$（每层加 $k-1=2$）；插入一个 $s=2$ 的池化后，其后每层的增量翻倍，**下采样以指数速度买感受野**（第 8 节深层网络能“看见”整图的算术基础）。

**1×1 瓶颈的省法**：$256\to256$ 通道的 $3\times3$ 卷积参数 $590K$；先 $1\times1$ 降到 64 再 $3\times3$ 再升回：$256\cdot64 + 9\cdot64\cdot64 + 64\cdot256 \approx 70K$，即 **8.4 倍压缩**，ResNet 瓶颈块的账本。

## 7.6 小结

卷积以局部连接与权值共享把图像先验写进结构，参数与输入尺寸解耦；感受野随深度（与下采样）累积，窄核堆深是感受野-参数量的最优解；1×1 管通道、空洞管分辨率、转置管上采样、可分离管移动端，四件变体各司一职。

第 8 节把这些零件装进历史演化线（LeNet 到 ResNet），看“更深”如何被一步步驯服。

> **面试视角**：输出尺寸公式是必考的“一分钟题”：给 $W/k/p/s$ 四个数现场算，配 padding 动机（步长整除不上补边界）的解释。参数量题紧随其后：$k^2 C_{in} C_{out}$ 与输入尺寸解耦是卷积的灵魂，追问会延伸到“两层 3×3 为何优于一层 5×5”（同感受野、更少参数、多一次非线性，VGG 论证）。变体题从表 3-6 里出：空洞卷积的等效核尺寸公式、深度可分离的参数压缩比推导（$k^2C_{in}+C_{in}C_{out}$ 对 $k^2C_{in}C_{out}$ 之比），能写出的都是加分项。

## 参考文献

1. Fukushima K. Neocognitron: a self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position[J]. Biological Cybernetics, 1980, 36(4): 193-202.
2. LeCun Y, Boser B, Denker J S, et al. Backpropagation applied to handwritten zip code recognition[J]. Neural Computation, 1989, 1(4): 541-551.
3. LeCun Y, Bottou L, Bengio Y, et al. Gradient-based learning applied to document recognition（LeNet）[J]. Proceedings of the IEEE, 1998, 86(11): 2278-2324.
4. Howard A G, Zhu M, Chen B, et al. MobileNets: efficient convolutional neural networks for mobile vision applications（深度可分离）[EB/OL]. (2017-04-17)[2026-12-22]. https://arxiv.org/abs/1704.04861.
5. Yu F, Koltun V. Multi-scale context aggregation by dilated convolutions[C]//International Conference on Learning Representations. 2016.
4. Goodfellow I, Bengio Y, Courville A. Deep Learning[M]. Cambridge: MIT Press, 2016.
