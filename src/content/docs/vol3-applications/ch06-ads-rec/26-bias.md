---
title: 偏差地图与纠偏
description: 训练数据是模型自身历史决策的沉淀——位置/曝光/多体裁/高热四偏差的共同病根与各自的药、位置偏差的三种解法与 CoEC、监控侧的自检——第 6 章的收束
---

模型的老师是**自己的历史决策**：用户只看到被展示的（曝光偏差）、前排天然多点（位置偏差）、视频天生碾压图文（体裁偏差）、爆款什么指标都好（高热偏差），模型从哈哈镜里学世界、又用学到的世界造下一面镜子。

**纠偏 = 打破自我强化的回环**——第 6 章的收束节，也是通往第 7 章（增长的增量思维）的桥。

## 26.1 四偏差对照表

**表 6-8　四偏差对照表**

| 偏差 | 现象 | 解法 |
|---|---|---|
| **位置偏差** | 前排天然高 CTR，位置红利被记成品质 | 位置当特征 + serving 置默认；位置塔；Above Click 口径 |
| **曝光偏差** | 只有被曝光的进训练集（SSB，第 7、12 节已治） | 全空间建模（ESMM 线）/ 看到概率双塔 |
| **多体裁偏差** | 图文/视频/直播天生指标不可比 | 分体裁多塔 + list-wise/贪心混排统一量纲 |
| **高热偏差** | 头部物料与活跃用户垄断信号 | 正则、采样加权（低活上采/高活降采，防过拟合）、迁移学习 |

## 26.2 位置偏差的三种解法（最高频考点）

**特征法**：position 作为特征进模型，**serving 时固定成默认值**（如 0），简单通用（第 2 章第 20 节偏差特征的正式版）。**浅塔法**：单独的 position 浅塔加到主预估上，serving 按期望位置或全置 0，位置效应与内容效应分开学。**样本法**：Above Click 口径，只有“被点击 item 上方”的未点击才算真负例（更严格的正负定义）。**CoEC**（Click over Expected Click）：CTR 换成“实际点击 ÷ 该位置期望点击”，得到**位置红利被除掉后的品质度量**（第 20 节统计特征的消偏件）。

## 26.3 统一视角与监控

四种偏差同一病根：**训练分布 ≠ 真实偏好分布**（反馈回路污染）；药也同一个方子的变体：

**把偏差因素显式建模再剥掉**（位置特征/看到概率/体裁塔）或

**重造无偏分布**（随机流量/IPW/全空间，第 5 章工具的第 N 次回归）。**监控侧自检**：分位置 CTR 曲线的斜率（位置红利强度）、新物料冷启动通过率（生态健康）、头部集中度（基尼/熵）；**偏差是持续监控的慢性病，不是一次纠完的工程**。

## 26.4 数值演算示例

**位置红利的一笔账**：位 1 的 CTR 4.0%、位 5 的 1.2%、位 10 的 0.5%：同一物料从位 5 挪到位 1，CTR 涨 3.3 倍，**裸 CTR 把 3.3 倍红利记成品质**；CoEC 归一后两者同（≈1.0），品质不变、只有位置变了。**回环的模拟**：高热物料因位置红利获得高 CTR → 模型给它更高分 → 更前排 → 更高 CTR，**三轮强化后头部集中度从 0.3 升到 0.6**（基尼）；位置特征 + serving 置默认切断其中一环（模型只学内容效应），集中度稳在 0.35。**体裁的量纲**：视频位均时长 60s、图文 8s，按裸时长排序永远视频在前；分体裁预估 + 统一“满意度分”（体裁内归一）后图文重获出场：**多样性不是道德选择，是纠偏的必然**。

## 26.5 小结

四偏差一病根（反馈回环）、两族药（显式建模剥除/分布重造）；位置偏差三解法与 CoEC 是工业日常；监控三指标管慢性病程。第 6 章至此收束，系统、召回、排序、机制、工程、评估六篇连成完整链路；第 7 章带着同样的“增量思维”进入用户增长：偏差的对面是**反事实**，增长的对面也是。

## 参考文献

1. Joachims T, Swaminathan A, de Rijke M. Unbiased learning-to-rank from biased feedback[C]// Proceedings of the 10th ACM International Conference on Web Search and Data Mining. 2017: 781-789.
2. Guo H, Yu J, Liu Q, et al. PAL: a position-bias aware learning framework for CTR prediction in live recommender systems[C]// Proceedings of the 13th ACM Conference on Recommender Systems. 2019: 452-456.
3. Ai Q, Bi K, Luo G, et al. Unbiased learning to rank with unbiased propensity estimation[C]// Proceedings of the 41st International ACM SIGIR Conference on Research and Development in Information Retrieval. 2018: 385-394.
