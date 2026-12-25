---
title: 准实验全家桶
description: 随机化不可得时借结构与断点——DID 的双重差分与平行趋势检验、合成控制的加权复制品、断点回归的局部准随机、方法对照表与“造小流量随机锚定”的标准收尾
---

策略全量推过了、政策按城市灰度了、用户自发领券了——这些“自然发生”的干预没法随机分配，但常常自带对照组的影子：别的城市、别的人群、断点另一侧。准实验方法把这些影子扶正成合法替身，**代价是每个方法押上一条结构性假设：假设崩则结论崩**，所以每个方法配一个崩塌信号（§9.4 的表是本节主交付）。

## 9.1 DID：双重差分

$$
\widehat{\mathrm{DID}} = \big(\bar Y_{T,\text{后}} - \bar Y_{T,\text{前}}\big) - \big(\bar Y_{C,\text{后}} - \bar Y_{C,\text{前}}\big).
\tag{9.1}
$$

第一次差分消两组固有差距，第二次消共同时间趋势：剩下的是效应。**平行趋势假设**：无干预时两组差距恒定。它

**不可直接检验**（反事实不可见），但可**侧面体检**：画

**事件研究图**（event study），观察干预前每期的两组差是否平坦（图 5-4(a) 绿色反事实即平行外推）；前趋势分叉即崩塌信号。附加假设：个体处理稳定（SUTVA 回归）与线性形式。

**标准误聚类到组 × 期**（第 5 节纪律）。工程要点：DID 的现代形态是

**双向固定效应回归**（个体与时间固定效应 + 干预交互项）。多期多组（各单元处理时点不一）时有个近年计量文献确认的系统陷阱：Goodman-Bacon（2021）分解证明 TWFE 估计量是一堆 2×2 比较的加权平均，其中“晚处理单元对已处理单元”的坏比较会污染权重，处理效应随时间变化时偏倚显著。标准修正是换估计器：Callaway 与 Sant'Anna（2021）先估各组-各期效应再聚合，Sun 与 Abraham（2021）以交互加权修正事件研究系数；工程口径：多时点 DID 直接用 CS/SA 类实现，配事件研究图（前期系数应压零）作平行趋势的体检。

![图 5-4 准实验的两件套](./assets/did-synth.svg)

## 9.2 合成控制：一个处理单元的定制替身

DID 需要多个处理单元；**只有一个**（某城市上线、某产品改版）时用合成控制：给处理单元找一组对照单元的**加权组合**，权重让“合成复制品”在干预前拟合处理组的前趋势（图 5-4(b)：紫线贴合方点、分叉即效应）。

权重通常约束非负和为一（外推可控，解释为“拼出的复制品”）。经典判例：Abadie、Diamond 与 Hainmueller（2010）研究加州 1988 年烟草税（Prop 99）的控烟效应，用其余三十八个州的凸组合拼出“合成加州”，处理后人均香烟销售的轨迹分离即政策效应；推断靠**安慰剂检验**（给每个对照单元轮流安上伪处理，看真实效应在伪效应分布中的秩）。当代升级是 SDID（Arkhangelsky et al., 2021）：在合成权重之上再加单元与时间固定效应，兼得 DID 的加性结构与合成控制的加权稳健性。

**崩塌信号**：拟合权重分散且前趋势贴不上（找不到相近的组合）；对照单元自身被波及（溢出污染复制品）。

## 9.3 RDD：断点附近的准随机

会员 601 分给权益、600 分不给：**断点附近 ±几分的人群近乎随机**（分数的微小扰动无人操纵），断点两侧的结局差即效应。

**内部效度最接近随机实验**的准实验（局部的随机性是真的），代价：只回答“断点附近”的**局部效应**（外推全人群要另付假设）。

**崩塌信号**：断点被操纵，即得分在断点处出现堆积/跳空（**McCrary 密度检验**：画得分直方图看断点两侧密度是否连续）；断点恰好与其他政策重合。

## 9.4 对照表与标准收尾

**表 5-3　准实验方法对照表**

| 方法 | 核心假设 | 适用 | 崩塌信号 |
|---|---|---|---|
| **DID** | 平行趋势 | 政策/灰度，有前后+对照 | 前趋势分叉（event study） |
| **合成控制** | 加权复制品可重现反事实 | 只有一个处理单元 | 权重分散/贴合差/对照被污染 |
| **PSM/IPW** | 可观测混杂无遗漏 | 自发策略（自然领券） | 不可观测选择偏差→敏感性分析 |
| **RDD** | 断点附近准随机 | 有门槛/规则线 | 断点密度堆积（McCrary） |

**面试标准收尾句**（背下来）：没有实验条件时按数据结构选：时间断点→RDD；有对照城市→合成控制；前后+对照→DID（配 event study）；纯观察→PSM/IPW+敏感性分析。**准实验的置信度永远低于随机实验，所以我会主动造小流量随机灰度来锚定**。最后半句把话题拉回主场，是被验证过的加分动作。

## 9.5 数值演算示例

**DID 的手算**：处理组前 50 后 58（差 +8）；对照组前 49 后 52（差 +3），$\mathrm{DID} = 5$。**反事实的读法**：若无干预，处理组“应”在 $50 + 3 = 53$，实际 58，缺口 5 即效应（图 5-4(a) 的绿色缺口）。**合成控制的一步**：三对照城权重 $(0.5, 0.3, 0.2)$、前趋势拟合残差 0.8；处理单元后 62、合成复制品后 57.5，效应 4.5；对照均值若为 54，**合成控制比朴素均值多捕 1.5**（前趋势贴合的红利）。**RDD 的局部**：断点 600，598–602 窗口内两侧各 200 人、权益侧留存 62%、无权益侧 55%，局部效应 +7 个点；窗口扫 {596, 600, 604} 看效应稳定性（局部多项式回归的带宽敏感性是 RDD 的标准质检）。

## 9.6 小结

DID 借时间趋势、合成控制借加权替身、RDD 借断点随机——三种“借来的随机性”各有押品与崩塌信号；对照表与收尾句把方法选择变成五秒钟的判断。观察篇还剩最后一族：从“平均效应”进到“个体异质性”，即 CATE 的建模（第 10–12 节），那是策略差异化投放的引擎。

> **面试视角**：“三种准实验各借什么随机性”是总纲题：DID 借时间趋势（平行趋势假设）、合成控制借加权替身（一个处理单元）、RDD 借断点（局部随机）。每种方法的崩塌信号要配套：平行趋势检验失败、捐助权重发散、McCrary 密度跳跃。“什么时候用合成控制而不是 DID”答处理单元只有一个或对照池异质。RDD 的 sharp/fuzzy 区分（断点处处理是否完全跳变）与带宽敏感性是深水追问。

## 参考文献

1. Card D, Krueger A B. Minimum wages and employment（DID 经典）[J]. American Economic Review, 1994.
2. Abadie A, Diamond A, Hainmueller J. Synthetic control methods for comparative case studies: estimating the effect of California's tobacco control program[J]. Journal of the American Statistical Association, 2010, 105(490): 493-505.
3. Goodman-Bacon A. Difference-in-differences with variation in treatment timing（TWFE 分解）[J]. Journal of Econometrics, 2021, 225(2): 254-277.
4. Callaway B, Sant'Anna P H C. Difference-in-differences with multiple time periods[J]. Journal of Econometrics, 2021, 225(2): 200-230.
5. Sun L, Abraham S. Estimating dynamic treatment effects in event studies with heterogeneous treatment effects[J]. Journal of Econometrics, 2021, 225(2): 175-199.
6. Arkhangelsky D, Athey S, Hirshberg D A, et al. Synthetic difference-in-differences（SDID）[J]. American Economic Review, 2021, 111(12): 4088-4118.
7. Thistlethwaite D L, Campbell D T. Regression-discontinuity analysis（RDD 起源）[J]. Educational and Psychological Measurement, 1960.
8. Angrist J D, Pischke J S. Mostly Harmless Econometrics: An Empiricist's Companion[M]. Princeton: Princeton University Press, 2009.
