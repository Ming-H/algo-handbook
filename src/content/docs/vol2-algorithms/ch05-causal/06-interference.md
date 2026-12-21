---
title: 网络干扰实验
description: SUTVA 破产的现场与三种设计：switchback 轮换（城市×时间片）、地理实验、社交簇分桶；干扰的检测设计与聚类分析纪律：双边市场与社交产品的实验改造
---

SUTVA 的第一条（个体不互相影响）在三类业务里系统性破裂：**双边市场**（网约车实验组降价抢走对照组的订单，对照组“被影响”，效应被稀释甚至反号）、**社交产品**（好友圈传播、实验组的新功能被对照组好友看见）、**共用资源**（实验组消耗推荐位/客服资源，拖累对照组体验）。此时常规 A/B 的“两组互为反事实”前提失效——**分桶的边界必须切得断干扰的传播路径**。

## 6.1 三种设计

**Switchback 轮换**（图 5-5）：按**城市 × 时间片**轮换处理/对照，同一时刻同一城市全员同策略（城市内部无组间干扰），城市间的残余渗透靠轮换图案在时间上抵消。代价三条：只能测**市场级效应**（个体异质性拿不到，设计上就不存在个体对照）；**标准误必须按时间片聚类**（第 5 节的纪律）；实验周期长（轮换要覆盖完整的周期性：工作日/周末）。**地理实验**（geo experiment）：城市级随机分组，是长期策略、供给侧策略（运力、补贴结构）的标准解；城市间有渗透时先聚**地理簇**（相邻城市打包）再随机。**社交簇分桶**（cluster randomization）：按社交图切连通分量、好友绑定同组，是社交传染类产品的定制解（图分割以切断跨组边为目标）。

![图 5-5 Switchback 轮换实验](./assets/switchback.svg)

## 6.2 工程纪律与干扰检测

**分析三纪律**：随机化单元=分析单元（市场/簇，标准误聚类到该层）；效应换算（市场级 ATE ÷ 市场规模 ≈ 个体级效应，有偏但可报）；灵敏度更低（有效样本 = 城市数 × 时间片数，CUPED 用城市级 pre 指标续命）。**干扰的检测设计**（不知道有没有干扰时）：**逐步放量**，观察效应是否随实验流量占比变化：效应恒定 ≈ 无干扰；效应随暴露比例缩水 ≈ 有干扰（实验组占比越大，对照组被稀释得越狠，表观效应越接近稀释后的世界）。经典的双臂随机化下无法区分“效应小”与“被稀释”。这个设计专门为区分二者而生（习题 5 的完整版）。

## 6.3 数值演算示例

**稀释的算术**：真实个体效应 +10%，市场内供需平衡使“实验组占比 $\pi$ 时表观效应 $\approx$ 效应 $\times(1-\pi)$”（一方抢另一方的量）：$\pi{=}0.5$（常规 A/B）测到 +5%，**低估一半**；$\pi{=}0.1$ 测到 +9%（十倍稀释下的 A/B 仍有偏但偏差小）；switchback（$\pi{=}1$ 或 0，全城同策略）测到的市场级效应是“+10% 对全市场的总量影响”（含市场均衡的二阶反馈，可能大于或小于个体加总，这是市场级效应的正确解读）。**switchback 的样本账**：20 城市 × 14 天 × 2 时间片/天 = 560 个“城市-时段”单元；效应的标准误 $\approx \sigma_{\text{市场}}/\sqrt{560/2}$。单元数是分子，**加城市或加天数是唯二扩容法**。**社交簇的切割**：10 万用户、平均好友 20 人，随机分桶下跨组边约 $10^6$ 条（组内传染全部变跨组污染）；按图聚簇（社区发现）后跨组边可压到 1% 以下。**先切图再随机**，顺序不可反。

## 6.4 小结

干扰的存在改写实验的单位：从“人”升到“市场/簇/时间片”，switchback 换市场级结论、地理实验换长期结论、社交簇换传播完整结论；分析纪律（聚类、换算、低灵敏度）随之升级。干扰检测（放量设计）回答“要不要换形”的前置问题。至此实验篇（第 4–6 节）形成完整链路：设计、读数、换形。下一节转入观测篇——没有实验条件时，用数据自身的结构尽量履约三大假设。

## 习题

1. 构造双市场供给共享的数值模型（两池订单按策略吸引力分流），复现“表观效应随实验组占比缩水”的曲线，并标出常规 A/B（$\pi{=}0.5$）的低估幅度。
2. 推导 switchback 估计的方差（时间片聚类的两因素结构），并说明为什么忽略聚类的“用户级 z 检验”会给出虚假显著。
3. 对比重构 switchback 的三种轮换图案（完全随机/平衡拉丁方/分层轮换）对时间效应与城市效应的对照效率。
4. 社交簇分桶中比较三种切图策略（随机/标签传播社区发现/metis 最小割）的跨组边比例与簇规模均衡性，并给出“切多少边值得”的权衡分析。
5. 设计并数值模拟一个“双臂随机化 + 暴露率变化”的干扰检测实验（如 $\pi\in\{0.1, 0.3, 0.5\}$ 三档），给出从斜率推断干扰强度的方法。
6. 实践题：为“司机端新派单算法”设计 switchback 方案：城市选择与分层、时间片长度（权衡周期性与剂量）、轮换图案、样本量估算、分析模型（固定效应回归）与护栏（司乘体验），写出全部参数与理由。

## 参考文献

1. Bojinov I, Simchi-Levi D, Zhao J. Design and analysis of switchback experiments[J]. Management Science, 2023.
2. Saveski M, Pouget-Abadie J, Saint-Jacques G, et al. Detecting network effects: Randomizing over randomized experiments[C]// Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2017.
3. Karrer B, Shi L, Bhole M, et al. Network experimentation at scale[C]// Proceedings of the 27th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2021.
4. Ugander J, Karrer B, Backstrom L, et al. Graph cluster randomization: Network exposure to universal vaccination[C]// Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2013.
