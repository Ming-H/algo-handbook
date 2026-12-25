---
title: CVR 预估与全空间纠偏
description: 训练在点击空间、推理在曝光空间的结构性偏差——SSB 与 DS 的诊断、ESMM 概率链及其遗留两病、ESCM2 的 IPW 因果修正、DCMT 的反事实双塔、延迟反馈的现实补丁——第 5 卷工具在预估模型的大规模实战
---

CVR（转化率）预估有个结构性错位：**训练样本只能来自点击空间**（转化标签只在点击后可见），**推理却要服务全曝光空间**：两个分布不一致，模型带着偏差出门。

本节讲三代纠偏（ESMM → ESCM2 → DCMT），这是**第 5 卷因果工具（IPW/反事实）在预估模型里的第一次大规模实战**。

## 12.1 两个病

**SSB（样本选择偏差）**：训练分布（点击样本）≠ 推理分布（曝光候选）：点击者是被 pCTR 筛过的子群（活跃偏多），规律不能直接外推。**DS（数据稀疏）**：点击样本只占曝光的 1–5%，正例（转化）更稀，是 CVR 塔欠拟合的天然温床。

## 12.2 三代纠偏

**ESMM**（第 11 节式 (11.1) 的回顾与新批评）：概率链 $pCTCVR = pCTR \times pCVR$ 让 CVR 作为中间变量被全空间间接优化、共享 embedding 治 DS，但遗留两病：**IEB 固有估偏**（链式估计的 CVR 系统性偏高）与 **PIP 独立性先验**（乘法联结忽略“转化依赖点击”的因果序）。**ESCM2**（SIGIR 2022）：把第 5 卷 IPW 搬进来：CVR 的 loss 按 $1/\hat{pCTR}$ 加权：

$$
\mathcal{L}_{\mathrm{IPS}} = \sum_{i \in \text{点击}} \frac{1}{\hat{pCTR}_i}\,\ell\big(y_i, \hat{pCVR}_i\big) \;\longrightarrow\; \text{全空间无偏}.
\tag{12.1}
$$

直觉：点击倾向小的样本（冷门人群）权重放大：**点击空间的加权经验 = 全空间的无偏估计**（第 5 卷命题的直接调用）；另有 DR 版双保险。

**DCMT**（蚂蚁 2023）：直接在全曝光空间训 CVR，障碍是“未点击样本的 CVR 无真值”，方案是

**事实塔 + 反事实塔**（把未点击样本“假设点击”喂反事实塔）双 IPW 纠偏 + 软约束防假负样本带偏，训练空间终于与推理空间对齐。

## 12.3 延迟反馈的现实补丁

转化回传慢（下单次日到账、激活三日回报）导致过早入训，“将转未转”被记负例、模型系统性低估。

**阶梯**：补发正样本 + 校准兜底（简单，翻案样本重复计权需校准）→ **DFM**（专建延迟分布模型、EM 联合训练，贵但准）→ **Bi-DEFUSE**（窗口内/窗外双头：窗内头保稳定、窗外头治延迟）。

## 12.4 数值演算示例

**IPW 的一步**：点击样本 A（$\hat{pCTR}=0.10$，冷门）与 B（$0.50$，活跃）：A 的 loss 权重 $10$、B 的 $2$：**A 代表的曝光人群是 B 的 5 倍，权重的倒数关系还原代表性**。无加权时模型被 B 类样本主导（活跃者的 CVR 规律外推到冷门者，SSB 的数值形态）。**IEB 的体验**：真 $pCVR = 0.05$、$pCTR$ 估计偏低 10%：链式导出的 $\hat{pCVR} = pCTCVR/\hat{pCTR}$ 偏高约 11%（除数偏小的放大），正是 ESMM 的系统性估偏来源。**延迟的一步**：转化半衰期 2 天、样本等 1 天入训：约 30% 的“将转”被记负，CVR 低估约 30% 乘以其占比；补发正样本（转正后重发一次）修正大头、残余由校准收回。

## 12.5 小结

CVR 纠偏史 = 第 5 卷因果工具的预估实战史：概率链（ESMM）→ IPW/DR（ESCM2）→ 反事实塔（DCMT）——SSB 与 DS 两个病逐一治理，延迟反馈在样本侧配平。下一节离开“模型怎么估得准”，看“一套模型怎么吃多个场景”与“粗排重排的位置学”。

> **面试视角**：“CVR 预估的两个病”：SSB（样本选择）与 DS（数据稀疏），ESMM 治前者、ESCM2 用 IPW/DR 治两者的更深一层。“为什么因果工具进来了”：延迟转化与全空间问题的本质是分布纠偏，第 5 卷 IPW 的工业实战。“延迟反馈怎么处理”：样本窗口配平、重要度加权或等待期重排。这节答好的标志是能画出概率链（曝光到点击到转化）与各模型的接入位置。

## 参考文献

1. Ma X, Zhao L, Huang G, et al. Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate[C]// Proceedings of the 41st International ACM SIGIR Conference on Research & Development in Information Retrieval. New York: ACM, 2018: 1137-1140.
2. Wang H, Chang T W, Liu T, et al. ESCM2: Entire Space Counterfactual Multi-Task Model for Post-Click Conversion Rate Estimation[C]// Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval. New York: ACM, 2022: 363-372.
3. Zhu F, Zhong M, Yang X, et al. DCMT: A Direct Entire-Space Causal Multi-Task Framework for Post-Click Conversion Estimation[C]// 2023 IEEE 39th International Conference on Data Engineering (ICDE). Piscataway: IEEE, 2023: 3113-3125.
4. Chapelle O. Modeling Delayed Feedback in Display Advertising[C]// Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. New York: ACM, 2014: 1097-1105.
