---
title: DPO 与对齐新路线
description: 把 RM+PPO 两步压成一步的闭式改写——DPO 损失的读法与等价性、与 RLHF 的工程对照、软肋与病象、GRPO 砍价值网络、RLVR 的可验证奖励——开源界的对齐默认
---

RLHF 绕两弯（学品味再追品味，第 8 节），DPO（Direct Preference Optimization，2023）发现**品味与策略可以直连**：偏好对（好/坏答案）本身就告诉策略怎么动，**数学上证明了偏好可直接优化**，显存减半、超参减半（图 4-4），成为开源界默认。

![图 4-4 RLHF vs DPO](./assets/rlhf-dpo.svg)

## 9.1 DPO 损失

$$
\mathcal{L}_{\mathrm{DPO}} = -\log\sigma\Big(\beta\Big[\log\frac{\pi(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)} - \log\frac{\pi(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}\Big]\Big).
\tag{9.1}
$$

**读法**：好答案 $y_w$ 相对参考模型的概率提升量，减坏答案 $y_l$ 的提升量，拉大这个差；β 就是 RLHF 里 KL 惩罚的角色（拴住别飘远）。**等价性一句话**：从 RLHF 目标可解出“最优策略 = 奖励的 logistic 函数”，把奖励用策略本身表示回代：**RL 问题变监督损失，是等价改写不是近似**（推导见第 8 节式 (8.1) 附近的衔接）。

## 9.2 工程对照与软肋

**表 4-5　RLHF 与 DPO 的工程对照**

| | RLHF | DPO |
|---|---|---|
| RM | 要 | 不要 |
| RL | PPO 在线采样 | 不要（离线偏好对） |
| 显存 | 4 模型 | 2（策略+参考） |
| 稳定性 | 炼丹 | 接近 SFT 的皮实 |
| 上限 | 在线探索略高 | 偏好数据质量封顶 |

**软肋**：离线方法，分布外学不到；偏好数据弱时**语气退化**（回答变短变谄媚的“DPO 病”）。**演化线**：IPO/SimPO（改损失治谄媚）、**GRPO**（DeepSeek：砍掉 PPO 的价值网络，组内采样互当 baseline，R1 的推理强化用它）、**RLVR**（以数学/代码的可验证奖励替代 RM，对齐新前沿）。工程现状的判例是 Llama 3：后训练以六轮“奖励模型→SFT→拒绝采样→DPO”迭代，论文明言弃用 PPO 类算法的原因是其稳定性与规模化更差；前沿闭源实验室的主线仍是 PPO 型在线 RLHF。

## 9.3 数值演算示例

**DPO 的一步**：偏好对 $(y_w, y_l)$、参考模型下概率均 $10^{-3}$；当前策略：$y_w$ 升到 $2\times10^{-3}$（比值 $\ln 2 = 0.69$）、$y_l$ 降到 $5\times10^{-4}$（$\ln 0.5 = -0.69$），括号内 $0.69 - (-0.69) = 1.38$；$\beta = 0.1$ → $\sigma(0.138) \approx 0.534$，损失 $-\ln 0.534 \approx 0.627$。训练目标：括号内再拉大（好答案继续升、坏答案继续降）→ $\sigma \to 1$、损失 → 0。**β 的手感**：β = 0.5 时同样的 1.38 → $\sigma(0.69)\approx0.666$，**β 大则同样的偏好差更快饱和**（对齐强度大、但飘离参考的风险同步增大；β 是“敢改多少”的旋钮）。**GRPO 的组内基线**：同题采 8 答、组平均 reward 0.3；某答案 reward 0.8，优势 $= 0.8 - 0.3 = +0.5$（无需价值网络拟合基线）：**组内对比替代 critic**（方差略高、省一个模型）。

## 9.4 小结

DPO 把对齐从“RL 工程”降维成“有标签的监督学习”（数学等价保证、工程成本减半）；软肋在离线与数据质量；GRPO/RLVR 沿“更少的中间件 + 更硬的奖励”继续演化。对齐篇（第 6–9 节）到此完成布局，下一节进入推理篇：解码策略。

> **面试视角**：“DPO 与 RLHF 的关系”是必考：答“从 RLHF 目标解出最优策略的闭式解再回代，等价改写而非近似”，这一句区分读过论文与否。第二题“DPO 的软肋”：离线（分布外学不到）与数据质量（谄媚病：回答变短变讨好）。第三题“GRPO 砍了什么”：价值网络，组内均值当基线（§9.3 的组内优势演算）。数字题即 DPO 一步的损失演算与 β 的读法（敢改多少的旋钮）。开放题“什么时候还用 PPO”：在线探索的收益大于工程成本时（前沿实验室的默认），业务侧默认 DPO 起步。

## 参考文献

1. Rafailov R, Sharma A, Mitchell E, et al. Direct preference optimization: your language model is secretly a reward model[C]//Advances in Neural Information Processing Systems 36. New Orleans: Curran Associates, 2023: 53728-53741.
2. Azar M G, Rowland M, Piot B, et al. A general theoretical paradigm to understand learning from human preferences（IPO）[C]//Proceedings of the 40th International Conference on Machine Learning. Honolulu: PMLR, 2023: 1416-1431.
3. Meng Y, Xia M, Chen D. SimPO: simple preference optimization with a reference-free reward[EB/OL]. (2024-05-23)[2026-12-22]. https://arxiv.org/abs/2405.14734.
4. DeepSeek-AI. DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning（GRPO）[EB/OL]. (2025-01-22)[2026-12-22]. https://arxiv.org/abs/2501.12948.
