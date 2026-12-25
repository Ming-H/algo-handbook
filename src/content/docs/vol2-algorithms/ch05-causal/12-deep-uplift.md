---
title: 深度 Uplift 模型
description: 两大偏置的深度战争——TARNet 的共享表征与 IPM 对齐、DragonNet 的三头噪声剔除、连续干预的 DRNet/VCNet、归纳偏置的 FlexTENet 与 EUEN、阿里的 DESCN 到美团的 DFCL 演化线
---

元学习器用现成模型拼增量，深度模型想在**一个网络里同时看到两个世界**：共享底层学共同表征、分叉头各学“有券/无券世界”的结局——**两头的输出相减即增量**。这项改造引入两场新的战争：

**混杂偏置**（两组人的表征空间没对齐，即第 2 节选择偏差的表示学习版）与

**归纳偏置**（结构自带的不合理假设：两个头该共享多少）。深度 uplift 的论文史就是往这两场战争投兵力的记录。

## 12.1 混杂偏置战场

**TARNet/CFRNet**（2017，里程碑）：共享表征塔 + 分叉双头（各走一组数据）。CFR 在表征上加 **IPM 分布对齐项**（MMD/Wasserstein 距离）：把两组的表征分布拉到重叠（对齐了才像“随机实验的数据”，第 8 节加权思想的表示学习版）；系数为零即 TARNet。**DragonNet**（2019）：三头结构，共享表征同时预测 $T$（倾向头）与 $Y$（结局头）。核心洞见：**$X$ 中与 $T$ 无关的部分是估增量的噪声**（只影响结局不影响分配，第 3 节后门准则的深度版：“只学该 adjust 的部分”）；附 targeted regularization 保稳健。**DESCN**（阿里 2022）：全空间多任务，同时治选择偏差（ESN 全空间网络可外挂任意 uplift 模型）与样本不平衡。

## 12.2 归纳偏置战场

**结构共享的三档**：shared-bottom（全共享，TARNet 的起点）、完全不共享（T-learner 的网络版）、**FlexTENet**（2021），两头之间加**共享塔**，每层由“私有子空间 + 共享子空间”拼接，**共享多少让模型自己学**；配套两招：参数正则（soft：两头参数差罚上界）与结构重参数化（hard：显式写死 $u_1 = u_0 + \tau$ 的可加结构，**EUEN** 的思路）。**EUEN/EEUEN**（阿里系）：显式建模 response = natural + uplift 的可加分解（对 logit 相加保数值域）；EEUEN 加曝光率子网治**触达偏差**（发了券没看见 ≈ 没干预，第 14 节落地的伏笔）。

## 12.3 连续干预与决策聚焦

券面额是连续值：**DRNet**（2020）按剂量分档、每档一个头（曲线被档位切硬）；

**VCNet**（2021）用**可变参数头**（头的权重由剂量算出）保证剂量-响应曲线连续。

**EFIN**（腾讯 2023）：self-attention 显式学 treatment 与非 treatment 特征的交互 + 干预约束模块平衡两组 ITE 分布。

**DFCL**（美团 2024）：**决策聚焦**：ML 阶段的损失直接对齐下游 OR（预算分配优化）的目标，治“预估更准 ≠ 决策更好”的错位（第 7 卷补贴系统的算法基座）。

## 12.4 两张战报表

**表 5-5　深度 uplift 的两大战场与代表武器**

| 战场 | 武器 | 代表 |
|---|---|---|
| 混杂偏置 | IPM 对齐 / 倾向头 / 噪声特征剔除 / 全空间 | CFRNet、DragonNet、DESCN |
| 归纳偏置 | 共享塔 / 可加结构 / 重参数化 | FlexTENet、EUEN、S-Net |

与纠偏通用分类的对齐（第 8 节回声）：混杂偏置四路，即匹配（PSM）、重加权（IPW）、**表征对齐（IPM 系，深度特供）**、GAN 对抗；归纳偏置三路，即两阶段（DML）、正则、结构设计。

## 12.5 数值演算示例

**IPM 的一步**：两组表征在某维的均值 $3.0$（处理）vs $1.0$（对照）、MMD 核宽 1：对齐损失 $\approx(3.0-1.0)^2 = 4$（线性核的简化）。梯度把两簇表征互拉；训练后期差缩到 $0.2$（损失 0.04），即“**看起来同分布**”的网络内部实现。**三头的一步**：某样本 $x$ 的倾向头输出 $\hat e = 0.9$（此人几乎必然领券）。DragonNet 的表征学习会**弱化其 $X$ 中与结局相关但与分配无关的部分**（反正两个世界都一样，对增量无信息）。**可加结构的一步**（EUEN）：自然转化 logit $= -1.5$（概率 0.18）、增量 logit $= +1.0$，合成 $-0.5$（概率 0.38）：**增量头只管抬升、天然保序保值域**（两个概率直接相加会爆 1，即 logit 域相加的必要性，第 11 节 EUEN 伏笔的兑现）。**共享塔的读法**：FlexTENet 训完后看共享子空间占比。占比高说明两世界规律相近（少花钱在私有头）、占比低说明干预彻底改变了行为模式（结构诊断的副产品）。

## 12.6 小结

深度 uplift 的全部演化压缩在两张战报表：表征对齐打混杂（IPM/三头/剔除）、结构设计打归纳（共享塔/可加分解/连续头）；从 TARNet 到 DFCL，重心从“估得准”移向“决策好”。

与元学习的分工收一句：**积木版灵活、深度版高维、树系版可解释**——三族在工业里按数据形态与延迟预算各就各位。

下一节解决所有 CATE 模型的共同考题：**没有真值的模型怎么评**。

> **面试视角**：“深度 uplift 在打哪两场仗”按两张战报表答：混杂偏置（表征对齐：IPM/三头/剔除）与归纳偏置（结构设计：共享塔/可加分解/连续头）。“TARNet 到 DFCL 演化了什么”：从估得准到决策好（决策聚焦的损失）。追问“什么时候值得上深度”答高维稀疏特征（行为序列、文本）与延迟预算允许离线训练的场景；表格与低延迟仍是树系的领地。三族分工一句收尾：积木灵活、深度高维、树系可解释。

## 参考文献

1. Shalit U, Johansson F, Sontag D. Estimating individual treatment effects: generalization bounds and algorithms[C]//Proceedings of the 34th International Conference on Machine Learning. Sydney: PMLR, 2017, 70: 4135-4144.
2. Shi C, Blei D, Veitch V. Adapting neural networks for the estimation of treatment effects[C]//Advances in Neural Information Processing Systems 32. Vancouver: Curran Associates, 2019.
3. Curth A, van der Schaar M. On inductive biases for heterogeneous treatment effect estimation[C]//Advances in Neural Information Processing Systems 34. Curran Associates, 2021.
4. Zhong K, Xiao F, Ren Y, et al. DESCN: deep entire space cross networks for individual treatment effect estimation[C]//Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. Washington: ACM, 2022.
5. Liu D, Tang X, Gao H, et al. Explicit feature interaction-aware uplift network for online marketing[C]//Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. Long Beach: ACM, 2023.
6. Zhou H, Huang R, Li S, et al. Decision focused causal learning for direct counterfactual marketing optimization[C]//Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. Barcelona: ACM, 2024.
