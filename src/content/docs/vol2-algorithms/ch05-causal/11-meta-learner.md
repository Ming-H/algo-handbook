---
title: 元学习家族
description: 用现成监督模型拼 CATE 的四种乐高——S/T/X/R 的结构、优缺与选型，DR-learner 的伪结局构造、DML 的残差正交与 Cross-fitting、标签变换法的成立条件
---

不发明新模型，把“增量”翻译成**现成监督学习器能算的量**——元学习器（meta-learner）是 CATE 建模的乐高学。四种基本积木（S/T/X/R）+ 两个稳健款（DR/DML）覆盖了工业界的大半江山；选型口诀藏在“数据怎么分、误差怎么叠”的账目里。

## 11.1 四种基本积木

**S-learner**（Single）：干预 $W$ 当普通特征，单模型 $\mu(x, w)$；预测时翻 $W$ 算两遍相减。**优**：无叠加误差、全数据训练、实现零成本。**缺**：$W$ 只是 $d$ 个特征之一，树分裂时容易被淹没（增量没被专门学）；要人工特征工程放大 $W$ 的存在感。**T-learner**（Two）：两组各训一个模型 $\mu_1(x), \mu_0(x)$，预测相减。**优**：直观、随机数据的好 baseline。**缺**：**双模型误差叠加**（相减放大共同误差）；两组数据量悬殊时弱侧模型崩（第 8 节正值性风险的表现）。**X-learner**（三步交叉修补）：(i) 两组各训基模型；(ii) **互相**到对方数据上预测，构造“近似增量”（处理组的反事实由对照模型代答、反之亦然）；(iii) 以近似增量为标签再训两个增量模型，倾向分加权合成（处理组占比小 → 更信“由对照组推出”的那个）。**专治组间样本失衡**；流程最复杂。**R-learner**：Robinson 分解，即最小化残差回归：

$$
\min_\tau\ \frac{1}{N}\sum_i\Big[\big(Y_i - \hat m(X_i)\big) - \tau(X_i)\,\big(W_i - \hat e(X_i)\big)\Big]^2,
\tag{11.1}
$$

**Y 残差对 W 残差回归，斜率即效应**（第 2 章最小二乘的因果回声）。灵活接任意基模型；效果全押在两个边缘模型（$\hat m, \hat e$）的精度上。结构对照见图 5-11。

![图 5-11 三种元学习器的乐高结构](./assets/meta-learners.svg)

## 11.2 两个稳健款

**DR-learner**：第 8 节的式 (8.2) 的伪结局 $\hat\varphi_i = \hat m_{W_i}(X_i) + \tfrac{W_i(Y_i - \hat m_{W_i}(X_i))}{\hat e(X_i)}$ 当作**监督标签**回归 CATE，把“双保险”从估计量升级为学习信号；$m$ 与 $e$ 一个准即无偏。**DML**（Double/Debiased Machine Learning）：与 R-learner 同骨架，理论升级在两处：**正交性**（Neyman 正交使 $\hat m, \hat e$ 的一阶误差不进入 $\tau$ 的估计，对边缘模型的慢速误差免疫）与 **Cross-fitting**（数据对半轮流当“估边缘”与“估效应”，防同一数据既造残差又回归残差的自指过拟合；名字里的 "double" 正是指同一数据被两个响应模型用了两次）。渐近正态、置信区间可推，**学术与严谨工业的首选**。

## 11.3 标签变换法与选型速查

**标签变换**（class transformation）：把 $(W, Y)$ 折叠成单标签 $Z$（随机五五开时 $Z = \mathbb{1}[W{=}Y]$，增量 $\to 2\,\mathbb{E}[Z]-1$），uplift 变普通二分类；通用版需按 $e(x)$ 加权。条件苛刻、工业少用，但思想常考。**选型速查**：

**表 5-4　元学习器选型速查表**

| 场景 | 首选 | 依据 |
|---|---|---|
| 随机数据、快速 baseline | T | 简单 |
| 观察数据、组间均衡 | S + 特征工程 | 全数据 |
| **处理组占比悬殊**（领券的总是少数） | X | 交叉补弱侧 |
| 要理论稳健上生产 | DR / DML | 双保险 + 正交 |
| 表格特征、要可解释 | 因果树/森林（第 10 节） | 叶即人群 |

## 11.4 数值演算示例

**六人表的 T 与 X**（第 2 节全表第三次复活，$X$ 充分版：设特征把 $\{1,3,5\}$ 与 $\{2,4,6\}$ 分成两簇）。**T**：$\mu_1$ 在处理组 $\{1,2,5\}$ 上学得 $\approx(3,4,5)$ 的规律、$\mu_0$ 在对照 $\{3,4,6\}$ 上学得 $(3,4,5)$。个体 1 的预测差 $\mu_1(x_1)-\mu_0(x_1)$：$\mu_0$ 对处理组个体是**外推**（没见过这类人），差值噪声大。**X 的修补**：$\mu_0$ 预测处理组得 $(2.5, 3.5, 4.5)$ → 处理组近似增量 $(0.5, 0.5, 0.5)$；以它为标签训 $\tau_1$，**外推误差被“增量标签”这一层吸收**（差值的共同误差在相减中部分抵消）。**R 的一步**：$\hat m$ 与 $\hat e$ 拟合后，个体 1 的 $Y$ 残差 $= 3-2.8 = 0.2$、$W$ 残差 $= 1-0.4 = 0.6$，斜率贡献 $0.2/0.6\approx0.33$；六人汇总按式 (11.1) 最小二乘收敛到真 CATE 附近（习题 2 的完整数字）。**Cross-fitting 的对照**：不做轮换时残差回归的样本内 $R^2 = 0.31$、换半分后跌到 $0.02$，**自指过拟合的量化暴露**。

## 11.5 小结

四种积木按“数据怎么分”排队（单模型/双模型/交叉/残差），两个稳健款把“边缘模型误差”用伪结局与正交性消化。与树系的分工：积木灵活、树系可解释。下一节把积木换成神经网络——两大偏置（混杂与归纳）的深度战争，以及工业演化线上的各路诸侯。

## 习题

1. 写出 X-learner 三步的完整算法（含倾向加权合成的公式），并推导“处理组占比趋零时合成权重倾向对照组模型”的极限行为。
2. 在六人表（$X$ 充分版）上完整跑 T/X/R 三法的预测数字，与真 CATE 对照；再跑一次 $X$ 不充分版，说明三者共同失败的原因。
3. 证明标签变换在随机五五开下的无偏性（$\mathbb{E}[Z] = \tfrac12(1+\mathrm{ATE})$），并给出通用版的加权修正。
4. 实现 DML 的最小版本（含 Cross-fitting），在模拟数据上对比“不轮换”的偏差；再扫描边缘模型质量（故意欠拟合），验证正交性带来的免疫。
5. 构造“双模型误差叠加”的数值演示：T-learner 两模型各有独立噪声 $\sigma$，相减后预测误差的方差量化；对比 S 在同一噪声下的表现。
6. 实践题：同一份随机实验数据上跑 {S, T, X, R, DR} 五学习器（基模型统一用 LightGBM），以第 13 节的 Qini 排名，验证选型表在你的数据上的成立与例外。

## 参考文献

1. Künzel S, et al. Metalearners for estimating heterogeneous treatment effects using machine learning（X-learner）[J]. Proceedings of the National Academy of Sciences, 2019.
2. Nie X, Wager S. Quasi-oracle estimation of heterogeneous treatment effects（R-learner）[J]. Biometrika, 2021.
3. Chernozhukov V, et al. Double/debiased machine learning for treatment and structural parameters[J]. The Econometrics Journal, 2018.
4. Kennedy E H. Towards optimal doubly robust estimation of heterogeneous causal effects（DR-learner）[EB/OL]. (2020)[2026-12-21]. https://arxiv.org/abs/2004.14497.
