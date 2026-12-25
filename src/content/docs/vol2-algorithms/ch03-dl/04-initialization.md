---
title: 权重初始化
description: 方差守恒的两个推导——Xavier 对称激活与 Kaiming 的 ReLU 修正、对称性破坏的必要性、与 BN 时代的关系，以及“初始化看第一轮”的实操检查
---

第 3 节把连乘病理讲完，初始化回答的是**第 0 步**的问题：权重放在哪，才能让第一轮前向不把信号压死、也不放大，第一轮反向不把梯度掐死。

它看似一次性小事（只影响起点），实则决定训练能否启动，第 3 节的图 3-3(b) 已给出实证：同为二十层前向，单位方差初始化坍缩六个数量级，Xavier/Kaiming 保持稳定。

本节先讲“为什么不能全零”（§4.1 对称性，常被答错），再做两个方差守恒的推导（§4.2），收于工程实操（§4.4）。

## 4.1 全零初始化：对称性之死

**标准误答**是“梯度为零所以不更新”，并不准确（首层对权重的梯度并不为零）。正确的答案是**对称性**：同层神经元若初值相同（全零是特例），则前向输出相同、反向收到的梯度相同、更新后仍然相同，**同层神经元永远同步**，一个宽度为 $m$ 的层等价于宽度 1，网络白宽。随机初始化的唯一使命就是**打破对称**，把神经元撒进参数空间的不同位置。顺带的直觉：初始化的方差不必大，只要非零且异号即可破坏对称；方差的具体大小才是下一节的主题。

## 4.2 方差守恒的两个推导

**目标**：前向时每层输出的方差 ≈ 输入方差（信号不衰减不放大）；反向时梯度方差同样守恒。两个推导共用一个引理：设输入分量独立零均值方差 $\sigma_x^2$、权重独立零均值方差 $\sigma_W^2$，则净输入 $z_i = \sum_{j=1}^{n_{in}} w_{ij}x_j$ 的方差为

$$
\mathrm{Var}(z_i) = n_{in}\,\sigma_W^2\,\sigma_x^2.
\tag{4.1}
$$

**推导一（Xavier，对称激活）**：要求 $\mathrm{Var}(z)=\mathrm{Var}(x)$，即 $\sigma_W^2 = 1/n_{in}$。反向通道对偶地给出 $2/n_{out}$（梯度经 $W^{\mathsf{T}}$ 传播，输入输出角色互换）；调和两个方向得

$$
\sigma_W^2 = \frac{2}{n_{in} + n_{out}} \qquad \text{（Xavier/Glorot）}.
\tag{4.2}
$$

**推导二（Kaiming，ReLU 修正）**：ReLU 砍掉负半轴，若输入零均值，输出方差减半（$z$ 对称分布，一半被置零）：$\mathrm{Var}(\mathrm{ReLU}(z)) = \tfrac12\mathrm{Var}(z)$。代入式 (4.1) 的守恒要求需把系数翻倍：

$$
\sigma_W^2 = \frac{2}{n_{in}} \qquad \text{（Kaiming/He）}.
\tag{4.3}
$$

**用 Xavier 配 ReLU 会怎样**：每层方差持续减半，若干层后信号坍缩（第 3 节的图 3-3(b) 中“ReLU+单位 init”曲线即此案的近亲）。初始化必须与激活函数**配套**。这个 $\tfrac12$ 的推导同时解释了 Kaiming 系数的来历：它不是经验拟合，是“ReLU 砍一半方差”的精确补偿。

## 4.3 其他路线与 BN 时代

**预训练初始化**：以他人在大数据上训得的权重为起点，是 NLP/CV 的范式级操作，其极致形态就是第 4 卷的“预训练-微调”世界。**正交初始化**：把权重矩阵初始化为正交阵（对 $W$ 做 QR 分解取 $Q$ 再乘缩放系数），谱半径精确为 1，前向各向同性放大；它与 Xavier/Kaiming 的关系是“逐元素方差守恒的升级版”：后者只在二阶矩意义上控方差，正交初始化直接控谱。理论线（Saxe et al., 2013 的深线性网络分析）表明正交初始化配合适当缩放可使任意深度网络的学习动力学接近“动态等距”，是深度学习理论少有的可解析结论；工程上对 RNN 的 $W_h$ 尤其常用（时间维连乘对谱半径最敏感，第 9 节）。**BN 时代的关系**：归一化把每层输入强行拉回健康区间，初始化的敏感度大幅下降（第 3 节手术二）。但“BN 治不好的部分”仍由初始化兜底：第一轮前向在 BN 统计生效前的瞬态、BN 自身参数（$\gamma,\beta$）的初值、以及无 BN 的结构（ResNet 的恒等分支）。实操口径：**框架默认（Kaiming 族）+ 与激活配套**即可，真正要盯的不是公式而是第一轮的健康信号（§4.4）。

历史注记：随机初始化与“打破对称”的必要性在八十年代的连接主义文献中已被认识（对称性问题的标准引文是 Bishop 1995 教材的 §4.4 与更早的 Rumelhart 等 1986 讨论）；方差守恒的系统推导则迟到 2010 年：Glorot 与 Bengio 从“保持激活方差与梯度方差”出发解出 $2/(n_{in}+n_{out})$，五年后 He 等为 ReLU 补上 $\sqrt{2}$ 的半砍补偿（原论文以 PReLU 的推广形式给出，普通 ReLU 是其 $\alpha=0$ 特例）。

## 4.4 数值演算与实操检查

**第一轮的体检**。以 Kaiming 初始化的十层 ReLU 网络跑一个 batch：逐层记录激活方差与梯度方差：健康体征是两条曲线在 $[0.5, 2]$ 的带内横盘；方差逐层走低（激活坍缩）、loss 首轮即 NaN（急剧增长）、或梯度方差首层比末层低两个数量级（回传病）。三者分别指向初始化过小/过大/激活不配套。这个“体检脚本十行”比背公式更常救急。

**数值一瞥**。$n_{in}=784$（MNIST 首层）：Xavier 标准差 $\sqrt{2/(784+256)}\approx0.044$；Kaiming（ReLU）$\sqrt{2/784}\approx0.051$，两值相差约 15%（标准差比 $\sqrt{(784+256)/784}\approx1.15$）。二十层连乘后方差相差 $1.33^{20}\approx 300$ 倍，**初始化的差异被深度指数放大**，这正是“看似小事、实为生死”的数学表述。

## 4.5 小结

初始化的双重使命：打破对称（随机即可）与方差守恒（Xavier 对称激活、Kaiming 补偿 ReLU 的半砍）。

两个推导共享“权重-输入独立零均值”的引理，系数全由守恒条件解出——**没有魔法常数，只有被精确补偿的损失**。

BN 降低了敏感度但没有取消问题；实操以第一轮体检代替公式背诵。

至此，训练三件套的前两件（反向传播算梯度、初始化定起点）就位，第三件（优化器怎么用梯度）是第 5 节的主场。

> **面试视角**：“为什么不能全零初始化”是本节的招牌题：标准误答是“梯度为零”，正确答案是同层神经元的对称性无法打破（§4.1，能答出这一层即超过多数候选人）。“Xavier 与 Kaiming 的区别”考 ReLU 砍半方差的补偿逻辑，追问会打到“$n_{in}$ 与 $n_{out}$ 各管前向还是反向”（$1/n_{in}$ 守前向激活方差、$1/n_{out}$ 守反向梯度方差、调和平均是折中）。反向场景题：设定“二十层网络训练 loss 恒为 NaN”的场景，从初始化过大的方差账（$4^{10}\approx10^6$）定位到缩放系数，是本节数值演算的直接应用。

## 参考文献

1. Glorot X, Bengio Y. Understanding the difficulty of training deep feedforward neural networks（Xavier 初始化）[C]//Proceedings of the 13th International Conference on Artificial Intelligence and Statistics. 2010: 249-256.
2. He K, Zhang X, Ren S, et al. Delving deep into rectifiers: surpassing human-level performance on ImageNet classification（Kaiming 初始化）[C]//Proceedings of the 2015 IEEE International Conference on Computer Vision. Santiago: IEEE, 2015: 1026-1034.
3. Saxe A M, McClelland J L, Ganguli S. Exact solutions to the nonlinear dynamics of learning in deep linear neural networks（正交初始化与动态等距）[C]//International Conference on Learning Representations. 2014.
4. Goodfellow I, Bengio Y, Courville A. Deep learning（§8.4 参数初始化）[M]. Cambridge, MA: MIT Press, 2016.
