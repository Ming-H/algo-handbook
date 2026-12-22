---
title: 蒸馏与投机解码
description: 大智慧小出力的两条路——软标签的暗知识与黑盒数据蒸馏、投机解码的草稿-验证循环与分布不变保证、加速的带宽根源、EAGLE 与 self-speculative——推理降本的收尾双招
---

两条推理降本路线一句话区别：**蒸馏**把大模型的能力**搬进**小模型（训练期、一次付清）；**投机解码**让小模型打草稿、大模型只验收（推理期、每次都跑但大模型只看不改）。

## 13.1 知识蒸馏

**软标签蒸馏**：teacher 的输出分布携带**类间结构**（猫-狗的 logit 差 < 猫-桌子，即“暗知识”），损失 = $\alpha\,\mathrm{KL}(\text{student} \| \text{teacher 软标签}) + (1-\alpha)\,\mathrm{CE}$，比硬标签信息多。**黑盒蒸馏**（LLM 时代主流）：只能要输入输出对，于是强模型造指令数据 → 小模型 SFT（**数据蒸馏**：DeepSeek-R1 的推理链蒸馏到 Qwen 小模型是标杆）。蒸馏与量化**正交可叠**（改能力 vs 改存储）。

## 13.2 投机解码

**循环**：小草稿模型自回归猜 $k$ 个 token（快）→ 大模型**一次并行验证**这 $k$ 个（大模型并行算 $k$ 个与算 1 个耗时相近，decode 是带宽瓶颈，第 11 节）→ 从第一个分歧点截断、分歧处按大模型分布重采。**分布不变保证**：接受-拒绝采样构造使输出分布**与直接用大模型完全一致**，零质量损失的纯加速（2–3 倍常见）。**变体**：self-speculative（草稿 = 自己的浅层/早退分支）、EAGLE（特征层猜），前沿在卷接受率。**适用**：草稿与目标同家族（分布近、接受率高）+ 负载不饱和。

## 13.3 数值演算示例

**暗知识的账**：teacher 对三类的 logits $(10, 8, 1)$，softmax（$T{=}1$）为 $(0.88, 0.12, 0.0001)$：硬标签只说“是猫”；$T = 4$ 软化后 $(0.58, 0.35, 0.06)$，**狗是“半个答案”的信息**（cat-dog 相近的暗知识显式化；温度在蒸馏与解码的两种用途在此对拍）。**投机的一步**：草稿猜 5 个 token、大模型验证到第 4 个分歧，接受 3 个 + 重采 1 个 = 4 token / 一次大模型前向（vs 逐 token 的 4 次前向），**约 3 倍提速**（再扣草稿模型自身的开销）；接受率 $p$ 与加速比的关系：每轮期望产出 $\approx (1 - p^{k+1})/(1 - p)$ 个 token（$k$ 为草稿长度）。**蒸馏 vs 投机的选择**：要训练资源、长期降本 → 蒸馏；只想加速现成大模型 → 投机（配同家族小模型）。

## 13.4 小结

软标签的暗知识与数据蒸馏是训练期的搬运；投机解码以“验证式并行”拿到分布不变的加速，是带宽瓶颈的对症解。两招与量化叠成推理降本的完整工具箱。下一节：怎么知道这些模型行不行，评测。

## 参考文献

1. Hinton G, Vinyals O, Dean J. Distilling the knowledge in a neural network[EB/OL]. (2015-03-09)[2026-12-22]. https://arxiv.org/abs/1503.02531.
2. Leviathan A, Kalman M, Matias Y. Fast inference from transformers via speculative decoding[C]//Proceedings of the 40th International Conference on Machine Learning. Honolulu: PMLR, 2023: 19274-19286.
3. DeepSeek-AI. DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning（推理链蒸馏）[EB/OL]. (2025-01-22)[2026-12-22]. https://arxiv.org/abs/2501.12948.
