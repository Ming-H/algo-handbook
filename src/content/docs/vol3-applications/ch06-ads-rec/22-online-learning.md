---
title: 在线学习
description: 天级到分钟级的模型更新——四段管线、实时样本不可 shuffle 与灾难性遗忘两大挑战、参数冻结/样本回放/蒸馏三味解药、冷启动的 mask embedding——分布漂移的正面作战
---

天级模型应对不了**分布漂移**：新广告上线一小时的流量模式、大促开始的瞬间变化——天级全盲。在线学习把更新从“天”提到“分钟”：实时拼样本、增量更新、自动上线；代价是流式世界的两条铁律与三味解药。

## 22.1 四段管线

**预测侧**：打分同时上报曝光/点击/特征日志。**样本侧**：以 request_id 实时 join 特征与 label（等回流窗口，正例延迟翻案的问题，第 7 节）。**训练侧**：实时消费样本增量更新（触发策略、超参在线调整）。**上线侧**：新模型自动评估 → 上线 → **回滚**（在线学习的失败半径大，安全网比离线更重要）。部署形态：共享存储热更（拷贝即生效，第 1 节训练-服务回路的实时版）。

## 22.2 两大挑战与三味解药

**挑战一：实时样本不可全局 shuffle**：每时刻的样本分布与全局差很远（时段效应）；**挑战二：灾难性遗忘**：直接增量训练（load 旧模型 train 新数据）被新分布带跑、老知识清零。**三味解药**：

- **参数冻结**：冻结 FC/Cross 等交叉结构参数，只更新 embedding：**漂移的是 User/Item 分布（新广告/新媒体），用户偏好规律（交叉结构所学）没变**；牺牲一点可塑性换稳定。
- **样本回放**：混入昨天“未来时段”的样本（过去一天当前小时之后的采样），让模型“看见明天”的分布预告；牺牲一点实时性。
- **蒸馏**：离线 teacher 约束在线 student（loss 加师生交叉熵，权重比 ≈ 1:0.2），原则是别离老师太远；两全其美的调和版。

## 22.3 冷启动的参数侧

在线学习的孪生问题：新 ID 的 embedding 随机初始化 → 随机性随矩阵乘扩散污染全模型。

**Mask Embedding**：embedding **全零初始化** + 训练时按概率 mask 成零向量，让上层“见过零向量”，冷启动样本不再引入噪声。

**wide 侧替换法**：wide 参数快速收敛到 $-4.5$（sigmoid(−4.5) ≈ 0.01 的先验）而冷参数还在原地，就用非零参数均值替换冷参数。

**分层频率哲学**：embedding 高频（在线流式）、交叉结构低频（天级全量），不同层不同节奏（第 2 章局部更新的工业完全体）。

## 22.4 数值演算示例

**遗忘的一步**：模型在白天样本上增量训练三小时，夜间模式（时段特征组合）的预测 AUC 从 0.72 掉到 0.65（遗忘量化）；加 20% 回放后 0.70，**回放按比例买回记忆**。**蒸馏权重的一步**：student 的即时 loss $\ell_s = 0.31$、师生交叉熵 $\ell_t = 0.08$，总损失 $0.31 + 0.2\times0.08 = 0.326$：师生项只占约 5% 却把 student 拴在 teacher 的吸引域内（漂移的自由度被软约束限幅）。**mask 的一步**：新广告 ID 的 embedding 全零，上层见到零向量（训练时见过 10% 的 mask）输出平滑；随机初始化版：embedding $\sim N(0, 0.1)$ 的 64 维向量经两层矩阵乘放大为输出扰动 ±0.3，**pCTR 从 0.010 跳到 0.015（虚高 50%）**，冷启动预算被随机性烧掉。

## 22.5 小结

在线学习以四段管线对抗漂移；“不可 shuffle + 遗忘”两条铁律由冻结/回放/蒸馏三味药各治一偏；冷启动的 mask embedding 与替换法守住参数侧。它与校准（第 21 节）构成“跟上分布”的双引擎：前者改模型、后者改输出。下一节：那些还没有数据的广告怎么办，冷启动与 EE。

## 参考文献

1. McMahan H B, Holt G, Sculley D, et al. Ad click prediction: a view from the trenches[C]// Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2013: 1-9.
2. Parisi G N, Kemker R, Part J L, et al. Continual lifelong learning with neural networks: a review[J]. Neural Networks, 2019, 113: 54-71.
3. Kirkpatrick J, Pascanu R, Rabinowitz N, et al. Overcoming catastrophic forgetting in neural networks[J]. Proceedings of the National Academy of Sciences, 2017, 114(13): 3521-3526.
