---
title: PEFT 与 LoRA
description: 参数高效微调的乐高——LoRA 的低秩旁路与 B 零初始化、任务增量低秩的合法性、与 Adapter/Prefix 的对照、QLoRA 的单卡 7B、秩与挂载位置的选型——1% 参数微调的工程家常菜
---

全参微调 7B 要几十卡；**LoRA**（Low-Rank Adaptation）冻结基座、旁挂一对小矩阵，可训参数降到 1% 以下、效果逼近全参，

**推理零成本**（训完可合并）。它是 SFT 的省算力姿势、灾难性遗忘的天然缓解（原权重不动）。

## 7.1 LoRA 本体

$$
h = W_0\boldsymbol{x} + \Delta W\,\boldsymbol{x} = W_0\boldsymbol{x} + BA\boldsymbol{x}, \qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r \ll \min(d, k).
\tag{7.1}
$$

**B 零初始化、A 高斯**：训练起点 = 原模型（$BA = 0$ 不破坏基座）。**低秩的合法性**：预训练权重高秩，但**任务间的增量本征维度低**：改行为不需要动全部自由度。挂载位置：通常 $W_q, W_v$（全挂效果更好但参数涨）；$\alpha/r$ 是等效学习率的一部分。**推理零成本**：$BA$ 可合并进 $W_0$，与 Adapter 的决定性差异。

## 7.2 家族对照与 QLoRA

**表 4-4　PEFT 方法族对照**

| 方法 | 思路 | 推理开销 |
|---|---|---|
| Adapter | 层间小瓶颈 MLP | **有**（结构变深） |
| Prefix/P-Tuning v2 | 虚拟 token 前缀 | 占上下文 + 显存 |
| **LoRA** | 低秩旁路 | **零**（可合并） |
| QLoRA | NF4 基座 + FP16 LoRA + 分页优化器 | 零 + 显存再降 |

**QLoRA**：基座 NF4 量化加载（7B 约 5GB）+ LoRA 旁路保持 FP16 + 分页优化器：**消费级单卡微调 7B–13B**（第 3 章第 17 节量化的训练版应用）。**选型动线**：有卡要极限 → 全参；常规业务 → LoRA（$r{=}16$ 起步）；显存见底 → QLoRA；只引导风格 → 先试 Prompt（不加参数）。

历史注记：LoRA 出自微软对“适配器为什么必须增加推理延迟”的追问（Hu et al., 2021），其低秩假设的先声是 Aghajanyan 等（2020）发现的**本征维度**现象：微调一个任务所需的自由度远小于参数总量。QLoRA（Dettmers 等，2023）把“量化基座 + 全精度旁路”组合推成单卡文化，其 NF4（4-bit NormalFloat）按正态分位数设计格点、双重量化把常数再压一轮，是“为权重分布量身定制的量化”而非均匀切分。

## 7.3 数值演算示例

**参数量的账**：$W_q$ 为 $4096\times4096$（16.8M 参数），LoRA $r=16$：$B(4096\times16) + A(16\times4096) = 131K$，**该层的可训比例 0.78%**；全模型（32 层 × $W_q, W_v$）：全参 6.7B → LoRA 约 8.4M：**0.13%**。**合并的一步**：训完 $W_0' = W_0 + BA$，一次矩阵加法、部署与基座同构：**零延迟代价的验证**。**秩的手感**：$r = 8$ 与 $r = 64$ 在风格迁移任务的效果差 <1%；复杂领域适配 $r$ 大者略胜：**边际收益递减，r 不是越大越好**。**QLoRA 的显存账**：7B FP16 全参 = 14GB 权重 + 梯度 14GB + Adam 状态 56GB ≈ 84GB+；QLoRA = NF4 权重 3.5GB + LoRA（FP16）+ 状态 ≈ **6–8GB：单卡 24GB 富余**。

## 7.4 小结

LoRA 以低秩旁路实现“1% 参数、95% 效果、零推理成本”：B 零初始化保起点、合并保部署；Adapter/Prefix 各有税、QLoRA 把门槛拉到消费级。它与第 6 节的 SFT 是“姿势 × 算力”的正交组合。下一节：SFT 之后的深水区：RLHF。

> **面试视角**：“LoRA 为什么用 B 零初始化”是第一题：训练起点等于原模型（$BA=0$），保住基座不被第一步更新破坏。第二题“低秩为什么合理”：任务增量的本征维度低（改行为不需要动全部自由度）。第三题“与 Adapter 的区别”：推理可合并、零延迟。数字题即 §7.3 的参数账（$r=16$ 挂 $W_q, W_v$ 约 0.13% 可训参数）与 QLoRA 的显存账（84GB 到 6–8GB）。追问“秩怎么选”答边际收益递减（$r=8$ 对 64 在风格任务差 <1%）、复杂领域适配再加大。

## 参考文献

1. Hu E J, Shen Y, Wallis P, et al. LoRA: low-rank adaptation of large language models[C/OL]//10th International Conference on Learning Representations. 2022. https://arxiv.org/abs/2106.09685.
2. Dettmers T, Pagnoni A, Holtzman A, et al. QLoRA: efficient finetuning of quantized LLMs[C]//Advances in Neural Information Processing Systems 36. New Orleans: Curran Associates, 2023: 10088-10115.
3. Aghajanyan A, Gupta S, Zettlemoyer L. Intrinsic dimensionality explains the effectiveness of language model fine-tuning（本征维度）[C]//Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing. Online and Punta Cana: ACL, 2021: 7319-7328.
4. Pfeiffer J, Kamath A, Rücklé A, et al. AdapterFusion: non-destructive task composition for transfer learning[C]//Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics. Online: ACL, 2021: 487-503.
