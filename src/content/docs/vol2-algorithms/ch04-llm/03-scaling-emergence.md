---
title: Scaling Law 与涌现
description: 幂律的工程预算学——Kaplan 与 Chinchilla 的配方之争、推理成本时代的过量训练、涌现的现象与争议（不连续指标伪影）——先算账再开工
---

损失随参数、数据、算力**幂律下降**——把账算清再开工，这是大模型时代的工程预算学（第 3 卷第 15 节偏差方差的规模化续篇）。

## 3.1 两个配方

**Kaplan（OpenAI 2020）**：损失随参数、数据、算力各自幂律下降（跨七个数量级成立）；给定算力的最优分配为 $N\propto C^{0.73}$、数据 $D\propto C^{0.24}$：**优先堆参数**（参数的幂指数是数据的三倍）。**Chinchilla（DeepMind 2022）**：同等算力下**参数与数据等比放大**：约 **20 token/参数**；按 Kaplan 训的模型普遍“训练不足”（GPT-3 的 175B/300B token 严重欠水）。**推理成本时代的修正**：Llama-3 的 8B 用 15T token（远超 Chinchilla 配比），**模型小点训久点部署便宜**：训练一次、推理千万次，账从训练侧挪到推理侧（第 3 章第 17 节的规模化回声）。三个时代收进一张表：

**表 4-3　Scaling 配方的三个时代**

| 时代 | 代表 | 给定算力怎么花 | 备注 |
|---|---|---|---|
| 参数优先（2020） | Kaplan/OpenAI | 堆参数、数据够用即可 | 后被证明普遍“训练不足” |
| 算力最优（2022） | Chinchilla/DeepMind | 参数与 token 等比，约 20 token/参数 | 同算力损失最低 |
| 推理最优（2023– ） | Llama-3 等 | 小模型 + 远超配比的 token | 训练账换推理账 |

值得强调两份文献的方法论地位：Kaplan 一系以受控实验拟合幂律外推大模型损失，使“训前算账”成为可能；Chinchilla 以四百余个模型的系统网格重估配比，纠正了整个行业的数据预算。二者一立一破，是大模型时代“实验科学”压过“经验炼丹”的标志性战役。

## 3.2 涌现与争议

小模型随机、规模过阈值后能力跳变（多步推理/ICL），机制解释：能力 = 多个子技能的合取，缺一环整体为零。

**争议**（2023）：换连续指标（token 级准确率）后曲线平滑：**涌现部分是“不连续评估指标的伪影”**。

务实结论：能力随规模渐变，评估方式决定它像跳变还是爬坡（面试提一句立刻显层次）。

## 3.3 工程意义

训练前用小模型族拟合幂律、外推大模型损失：**立项依据**；三者的预算分配有了理论；小模型 + 过量数据 + 蒸馏 = 性价比路线的合法性来源。

## 3.4 数值演算示例

**配比对照**：算力 $C$、按 Chinchilla 应训 $N^* \approx \sqrt{C/20\cdot c}$（简化）；GPT-3 量级 $C$ 下：Kaplan 给 175B/0.3T、Chinchilla 给 70B/1.4T：同算力损失更低约 4%（Chinchilla 论文实测）；Llama-3 的 8B/15T：**单位参数的 token 数 1875 = 配比的 94 倍**：推理时代的极致。**外推的一步**：3 组小模型 $(N, L)$ = $(1\text{B}, 2.5), (3\text{B}, 2.3), (7\text{B}, 2.15)$ 拟合 $\ln L = a - b\ln N$：斜率 $b \approx 0.15$ → 70B 的外推损失 $\approx 1.85$，**立项前把回报率算成一条线**。**涌现的指标实验**：同一模型族的 exact match（0/1）曲线在 10B 跳变、token accuracy 平滑上升：**换尺子换结论**。

## 3.5 小结

幂律给预算学（配比之争的本质是训练-推理的账本转移）；涌现描述现象但有指标伪影的争议：别当玄学。掌握“小模型外推大损失”的立项纪律。下一节：Transformer 的位置问题：RoPE 与外推。

> **面试视角**：“Kaplan 与 Chinchilla 的区别”是本节必考，答配比之争（堆参数对参数数据等比、约 20 token/参数）并补 GPT-3 175B/0.3T 欠训练的判例。第二梯队：“涌现及其争议”（Wei 2022 的阈值跳变现象、Schaeffer 2023 的不连续指标伪影批评），能同时说两面即显层次。“现在为什么又过量训练”（推理成本时代的账本转移，Llama-3 8B/15T 的 94 倍配比）是区分“读过论文”与“跟过工程”的题。手算题即 §3.4 的幂律外推：三组小模型拟合 $\ln L = a - b\ln N$ 再报 70B 的损失。

## 参考文献

1. Kaplan J, McCandlish S, Henighan T, et al. Scaling laws for neural language models[EB/OL]. (2020-01-23)[2026-12-22]. https://arxiv.org/abs/2001.08361.
2. Hoffmann J, Borgeaud S, Mensch A, et al. Training compute-optimal large language models[EB/OL]. (2022-03-29)[2026-12-22]. https://arxiv.org/abs/2203.15556.
3. Wei J, Tay Y, Bommasani R, et al. Emergent abilities of large language models[J]. Transactions on Machine Learning Research, 2022: 1-21.
5. Schaeffer R, Miranda B, Koyejo S. Are emergent abilities of large language models a mirage?[C]//Advances in Neural Information Processing Systems 36. New Orleans: Curran Associates, 2023: 55565-55581.
