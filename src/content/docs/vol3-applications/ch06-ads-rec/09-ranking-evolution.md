---
title: 精排演化：特征交叉的军备赛
description: CTR 模型二十年的主线：LR 人工交叉、Wide&Deep 记忆泛化分工、DeepFM 全自动二阶、DCN 显式高阶、AutoInt 注意力交叉；怎么让模型自动学交叉
---

CTR 模型二十年（2013–2023）的主线只有一条：**怎么让模型自动学特征交叉**。“北京 × 男生 × 深夜 × 烧烤”的点击率不是四个特征各自贡献的加权和。早期靠人工造交叉（特征工程师的体力活），深度模型入场后，一切演化围绕“**自动化交叉**”展开（表 6-6）。

**表 6-6　CTR 预估模型特征交叉方式的演化**

| 模型 | 年代 | 交叉方式 | 记忆点 |
|---|---|---|---|
| LR | ~2013 | 人工 | 特征工程定生死 |
| FM | 2010s | 隐向量二阶 | 稀疏交叉可学（第 2 卷第 4 节） |
| **Wide&Deep** | 2016 | Wide 记忆 + Deep 泛化 | 双路分工的祖师爷 |
| **DeepFM** | 2017 | FM 换掉 Wide 侧 | 交叉全自动 + 共享 embedding |
| **DCN** | 2017 | Cross 网络显式高阶 | 每层一阶交叉、参数极少 |
| **AutoInt** | 2019 | 多头自注意力 | 字段间 attention 交叉 |

## 9.1 Wide&Deep：记忆与泛化的分工

Wide 侧 = LR 喂人工先验特征（**记忆**能力，把历史共现背下来）；Deep 侧 = embedding + MLP（**泛化**能力，embedding 相似性外推到未见组合）。

两侧各配各的优化器（Wide 用 FTRL+L1 要稀疏、Deep 用 AdaGrad）。

**Wide 侧是辅助**：喂业务认定的重要特征，防 Deep 侧过分放飞（隐性正则）。

这一“双路分工”的配方成为后续无数模型的模板（包括第 2 卷 LoRA 的“固定 + 可学”思想回声）。

## 9.2 DeepFM 与 DCN：全自动交叉

**DeepFM** 把 Wide 侧换成 FM，二阶交叉自动学（线性时间计算复用第 2 卷第 4 节的命题 4.1）、FM 与 DNN **共享 embedding**（省参数 + 端到端）；代价：要求所有 field 的 embedding 等长。**DCN 的 Cross 网络**：

$$
\boldsymbol{x}_{l+1} = \boldsymbol{x}_0\,\boldsymbol{x}_l^{\mathsf{T}}\boldsymbol{w}_l + b_l + \boldsymbol{x}_l,
\tag{9.1}
$$

每层做一次“$\boldsymbol{x}_0$ 与当前的交叉”，$L$ 层 ≈ $L{+}1$ 阶**显式**交叉；每层仅 $w_l, b_l$ 两组参数（复杂度增量可忽略）。

DCNv2 把标量权重升级成矩阵（表达力 ↑）再低秩分解（成本 ↓）。

**AutoInt**：各 field 的 embedding 摞成矩阵、套标准 Transformer，自注意力做“字段对字段”的加权交叉；缺点（等长要求 + 只交叉不压缩）使其常作**模块**嵌入大模型而非端到端主力。

## 9.3 后深度时代的两条主线

2016–2021 的“大替换”完成后，模型结构上的跃进时代结束：剩余的两条主线是

**保效果压体积**（知识蒸馏压缩线上模型）与

**数据特点微创新**（多任务多目标，第 11 节），**精雕细琢取代革命**。

## 9.4 数值演算示例

**Wide&Deep 双优化器的一步**：某交叉特征（“青年 × 美妆”）历史 CTR 极高，Wide 侧 FTRL 把权重推到 2.1（记忆直接兑现）；Deep 侧对未见组合（“中年 × 美妆新品牌”）靠 embedding 距离泛化给 0.3。**两路在预测时相加**：已见组合吃记忆的准、未见组合吃泛化的稳。**Cross 层的一步**：$\boldsymbol{x}_0 = (1, 2)$、$\boldsymbol{w}_0 = (1.0, 0.5)$、$b=0$、$\boldsymbol{x}_0$ 自身为首层输入，$\boldsymbol{x}_1 = \boldsymbol{x}_0\boldsymbol{x}_0^{\mathsf{T}}\boldsymbol{w}_0 + \boldsymbol{x}_0 = (1,2)\times2 + (1,2) = (3, 6)$，二阶项（$x_i x_j$）已经显式出现；再叠一层即三阶——**阶数按层数购买、参数按维数线性**。**等长约束的账**：DeepFM 要求 8 维 field 与 64 维 field 同为 32 维（信息受损换来 FM/DNN 共享 embedding 的参数节省，第 2 卷第 4 节讨论的工程版）。

## 9.5 小结

特征交叉的军备赛从人工（LR）到半自动（W&D）到全自动（DeepFM/DCN/AutoInt），演化逻辑始终是“把特征工程师的先验换成结构里的可学参数”。这条线的终点（精雕细琢时代）与多任务线（第 11 节）、序列线（第 10 节）合流成当代精排的三大件。下一节先把“多任务”之前的重要插曲讲完：行为序列。

> **面试视角**：“精排的演化逻辑”一句话总纲：把特征工程师的先验换成结构里的可学交叉（LR 人工、W&D 半自动、DeepFM/DCN 全自动）。“FM 与 DeepFM 的关系”：FM 给 Embedding 交叉、DNN 补高阶，共享嵌入是关键。“DCN 的 cross 层在学什么”：有限阶的显式多项式交叉。“AutoInt 用什么结构”：多头注意力做特征选择。追问“全自动化有无代价”：可解释性与特征先验仍有价值，工业实践混合使用。

## 参考文献

1. Cheng H T, Koc L, Harmsen J, et al. Wide & deep learning for recommender systems[C]//Proceedings of the 1st Workshop on Deep Learning for Recommender Systems. New York: ACM, 2016: 7-10.
2. Guo H, Tang R, Ye Y, et al. DeepFM: a factorization-machine based neural network for CTR prediction[C]//Proceedings of the 26th International Joint Conference on Artificial Intelligence. Melbourne: AAAI Press, 2017: 1725-1731.
3. Wang R, Fu B, Fu G, et al. Deep & cross network for ad click predictions[C]//Proceedings of the ADKDD'17. New York: ACM, 2017: 1-7.
4. Wang R, Shivanna R, Cheng D, et al. DCN V2: improved deep & cross network and practical lessons for web-scale learning to rank systems[C]//Proceedings of the Web Conference 2021. New York: ACM, 2021: 1785-1797.
5. Song W, Shi C, Xiao Z, et al. AutoInt: automatic feature interaction learning via self-attentive neural networks[C]//Proceedings of the 28th ACM International Conference on Information and Knowledge Management. New York: ACM, 2019: 1161-1170.
