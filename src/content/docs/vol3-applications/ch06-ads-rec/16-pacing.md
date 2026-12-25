---
title: 预算平滑 pacing
description: 预算分配曲线与消耗跟踪的双层控制——流量预估与全局配对、概率 drop 与出价两个执行旋钮、边际收益均衡的理论依据——钱要花得完也要花得好
---

预算给多了会“上午烧完下午流拍”（预算约束硬性的广告无法全天参竞），给少了错过优质流量。

pacing 管**两件事**：预算**按什么曲线**花出去（分配），引擎**怎么跟住**这条曲线（控制）。

它是平台视角的长期生态工程（广告主能花完预算、流量全天均衡），与 oCPC（广告主视角的成本效率）构成机制篇的两层嵌套。

## 16.1 第一问：预算怎么分配

**按流量走**（主流）：时序模型（ARIMA 类）预估总流量趋势 + ML 预估细粒度偏移，预算跟流量曲线分配（流量大的时段多分，**不是平均分**）；多计划抢同段流量时是**二部图匹配**（Dual / High Water Mark / SHALE 三经典解）。**按效果反馈**：历史转化好的时段多分。**理论依据**（机制层的最优性）：预算约束下的全局最优不是“谁 eCPM 高就瞬间花完”，而是**边际收益均衡**，即每个时段花到的最后一分钱的期望收益相等（经济学的水往低处流）。

## 16.2 第二问：怎么跟住曲线

**两个执行旋钮**：**概率 drop**：随机丢弃一部分参竞请求（控“参与竞价的量”）；**出价调节**：调出价高低改竞胜率（控“竞得的单价”）。**组合拳**：大偏差用概率（粗调）、细调用出价（与 oCPC 的 PID 嵌套：pacing 管总量、PID 管单位成本：同一套控制数学、两个控制目标）。

## 16.3 数值演算示例

**边际均衡的一步**：两时段流量质量不同，上午单位预算的期望转化 1.2、下午 1.5，预算该从上午挪到下午直到两者相等（下午流量被买贵后边际收益降）；均衡点：上午花 300、下午 700（边际均 1.05），**比“上午烧完”多产出 18%**。**概率 drop 的账**：期望消耗曲线要求当前时段花 100 元、裸跑预估 150，drop 率 $= 1 - 100/150 = 33\%$，**均匀随机**丢请求（不能挑流量，挑了就破坏与分配曲线的对应）。**经典论文坐标**（第 1 版素材保留）：雅虎（EC 2007）、Turn（ADKDD 2013）、LinkedIn（KDD 2015）——预算约束下的在线分配三部曲。

## 16.4 小结

pacing 的两层：分配曲线（跟流量、全局匹配）+ 跟踪控制（概率与出价双旋钮）。边际收益均衡是“为什么平滑”的理论答案，与 oCPC-PID 的嵌套完成机制侧的完整控制栈。下一节：让广告主实时入场的 RTA。

> **面试视角**：“预算为什么要平滑”：边际收益均衡的理论答案加用户体验与竞价的实践理由（集中消耗互相踩踏、抬价伤自己）。“分配曲线怎么定”：跟流量曲线（按预估流量分布分日预算）加全局匹配。“跟踪控制的两旋钮”：概率与出价，各治曝光量与竞争强度。“pacing 与 oCPC 怎么共存”：嵌套控制栈，外层花得匀、内层控成本。

## 参考文献

1. Abrams Z, Mendelevitch O, Tomlin J. Optimal Delivery of Sponsored Search Advertisements Subject to Budget Constraints[C]// Proceedings of the 8th ACM Conference on Electronic Commerce. New York: ACM, 2007: 272-278.
2. Lee K C, Jalali A, Dasdan A. Real Time Bid Optimization with Smooth Budget Delivery in Online Advertising[C]// Proceedings of the 7th International Workshop on Data Mining for Online Advertising (ADKDD 2013). New York: ACM, 2013: 1-9.
3. Xu J, Lee K C, Li W, et al. Smart Pacing for Effective Online Ad Campaign Optimization[C]// Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2015: 2217-2226.
