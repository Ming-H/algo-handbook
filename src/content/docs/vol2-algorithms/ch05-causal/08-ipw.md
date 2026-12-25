---
title: IPW 与重加权
description: 逆概率加权的抽样调查血统、Horvitz-Thompson 估计量、极端权重的治理（截断/稳定权重/CBPS）、双重稳健估计的构造与直觉、以及它在广告 CVR 纠偏中的远征
---

PSM 给处理组找替身、扔掉配不上的样本；

**逆概率加权**（IPW）换一条路：不扔人、**给每个人调音量**——被干预概率低却干预了的人放大权重，把观察组加权成“人人等概率被干预”的伪随机世界。两法同源（都吃 $e(x)$）、各有病理，工业上常与结果模型组合成

**双重稳健**（DR），即本节的压轴。

## 8.1 权重的来源：抽样调查的血统

$$
\hat\tau_{\mathrm{IPW}} = \frac{1}{N}\sum_{i=1}^{N}\Big[\frac{W_i Y_i}{e(X_i)} - \frac{(1-W_i)Y_i}{1 - e(X_i)}\Big].
\tag{8.1}
$$

直觉（抽样调查的古老智慧）：某群体入样概率只有 10%，要还原全体民意就把这群体每人权重 ×10。

式 (8.1) 的两项各是这个逻辑：处理组按 $1/e$ 加权还原“全体都被干预”的世界、对照组按 $1/(1-e)$ 还原“全体都不被干预”的世界，两世界均值之差即 ATE（Horvitz–Thompson 估计量的因果版）。

**与 PSM 的对偶**：匹配是“扔掉配不上的”，加权是“把配不上的调大声”；匹配丢样本、加权留全量但方差敏感（§8.2）。

## 8.2 极端权重与治理

IPW 的软肋由式 (8.1) 直读：$e(X_i) \to 0$ 的处理组样本权重急剧增长：**单个样本主导估计**，方差失控（有效样本量塌缩为 $(\sum w)^2/\sum w^2$）。治理三件：

**截断**（trim：权重截在如 1%/99% 分位，有偏但方差稳）；

**稳定权重**（stabilization：分子换成边际概率 $P(W{=}1)$，即分子分母同尺度，权重波动骤减，估计目标不变）；

**协变量平衡权重**（CBPS：不再拟合似然、直接以“加权后协变量平衡”为目标解 $e$，即**瞄准病根下药**：倾向模型的用途是平衡而非预测准）。第 7 节的图 5-7(b) 中两分布无重叠端的样本即重灾区。

## 8.3 双重稳健：不把鸡蛋放一个篮子

同时建结果模型 $m_w(x) = \mathbb{E}[Y\mid X, W{=}w]$ 与倾向模型 $e(x)$，组合成：

$$
\hat\mu_{\mathrm{DR}} = \frac{1}{N}\sum_i\Big[\hat m_{W_i}(X_i) + \frac{W_i\big(Y_i - \hat m_{W_i}(X_i)\big)}{e(X_i)}\Big],
\tag{8.2}
$$

> **命题 8.1（双重稳健性）** 只要 $m$ 与 $e$ **其一**正确，$\hat\mu_{\mathrm{DR}}$ 即无偏；两者皆错时偏差是二阶乘积（比单一模型的偏差温和）。
>
> **证明**（梗概）：若 $e$ 准，第二项是 IPW 残差的无偏还原（期望零），第一项任意；若 $m$ 准，第二项的残差期望为零，第一项已是好估计。错误以乘积形式进入。$\blacksquare$

代价：维护两个模型。DR-learner（把 DR 伪结局当监督信号学 CATE）在第 11 节的元学习家族中出场。

## 8.4 远征：广告 CVR 的样本纠偏

同一数学在广告场景的化身（第 6 卷的预演）：CVR 模型在**点击空间**训练、却要在**曝光空间**推理：训练分布被“谁会点”筛过（样本选择偏差）。

修法：点击空间内的 CVR loss 按 $1/\hat{\mathrm{pCTR}}$ 加权，把点击样本加权还原成曝光世界的无偏估计（ESCM2 的 IPS 损失）。

**一套数学、两片战场**：营销的“谁领券”与广告的“谁点击”是同一种选择偏差的两种呈现。

## 8.5 数值演算示例

**六人表的 IPW**（续第 7 节的 $e$ 设定，设估得 $e = (0.3, 0.4, 0.6, 0.7, 0.7, 0.3)$，前三个为处理组 $W{=}1$、后三对照）。处理项：$3/0.3 + 4/0.4 + 5/0.7 = 10 + 10 + 7.14 = 27.14$；对照项：$3/0.4 + 4/0.3 + 5/0.3 = 7.5 + 13.33 + 16.67 = 37.5$。各除以人数后 $\hat\tau = 9.05 - 12.5 = -3.45$？注意归一化口径（Horvitz–Thompson 的分母是 $\sum W/e$ 而非 $N$）：处理侧均值 $27.14/(1/0.3+1/0.4+1/0.7) = 27.14/7.26 = 3.74$；对照侧 $37.5/(1/0.4+1/0.3+1/0.3)=37.5/9.17 = 4.09$，$\hat\tau = -0.35$。**两种口径给出不同数**（Hájek 分母归一更稳），且都偏离真 ATE $0.83$，因为这张表的 $X$ 本就不充分（与第 7 节同一条教学线：**估计器没有魔法，假设才是主角**）。**权重急剧增长的手感**：一个 $e{=}0.02$ 的处理组样本权重 = 50：它的结局在估计里顶 50 个人；截断到 10 后偏差少许、方差骤降。**稳定权重的一步**：边际 $P(W{=}1) = 0.5$，稳定权重 $= 0.5/e$：原 50 倍的变 25 倍、原 1.25 倍的变 0.625，**波动的绝对幅度同比例压缩而方向信息保留**。

## 8.6 小结

IPW 用“称重”替代“配对”：Horvitz–Thompson 的血统、极端权重的三味药（截断/稳定/CBPS）、DR 的双保险构造（命题 8.1）。PSM 与 IPW 是同一目标（重造伪随机）的两种会计，DR 把两套账并起来。下一节转向时间与结构借来的随机性：准实验全家桶。

> **面试视角**：“IPW 与 PSM 的区别”是必考对题：配对扔样本对称重不扔样本，同一目标（重造伪随机）的两种会计。“极端权重怎么治”三味药（截断、稳定化、CBPS）按顺序答。“双重稳健为什么稳健”答命题 8.1 的双保险构造：倾向模型与结局模型任一正确即一致，能写出 $\hat\mu_{\mathrm{DR}}$ 的一般形式即到位。场景题“广告 CVR 的样本纠偏”是工业招牌（点击才能看到转化、点击非随机）：IPW 用 $1/P(\text{click})$ 把被截断的分布称回去。

## 参考文献

1. Horvitz D G, Thompson D J. A generalization of sampling without replacement[J]. Journal of the American Statistical Association, 1952.
2. Robins J M, Rotnitzky A. Comment on “Inference for semiparametric models” by Bickel and Kwon（DR 估计）[J]. Statistica Sinica, 2001.
3. Imai K, Ratkovic M. Covariate balancing propensity score（CBPS）[J]. Journal of the Royal Statistical Society: Series B, 2014.
4. Wang H, Chang T W, Liu T, et al. ESCM2: entire space counterfactual multi-task model for post-click conversion rate estimation[C]//Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval, 2022（IPS 在 CVR 的应用）.
