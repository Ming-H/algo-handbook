---
title: RLHF
description: 人类反馈强化学习的三阶段流水线——排序标注的廉价性、奖励模型的 Bradley-Terry 损失、PPO 的目标与 KL 项防 reward hacking、四模型显存与工程痛点——InstructGPT 的经典配方
---

SFT 教“怎么回答”，RLHF 教“**哪个回答更好**"。品味这类说不清标准的东西，比较式反馈比示范教学教得动（第 5 卷第 8 节偏好思想的对齐版）。

## 8.1 三阶段

**阶段一 SFT**：指令示范微调出初始会话能力。**阶段二 RM（奖励模型）**：同一 prompt 采多个回答、**人标排序**（A > B > C），RM 学习输入 （prompt, 回答） 输出标量分：损失为 Bradley-Terry 排序损失（两两比较）。**排序标注的廉价性是根基**：写标准答案难、圈出更好的一份容易。**阶段三 PPO**：策略 = 当前 LLM、动作 = 生成 token、奖励 = RM 打分，目标带 KL 惩罚：

$$
\max_\pi\; \mathbb{E}\big[r(x, y)\big] - \beta\,\mathrm{KL}\big(\pi\,\|\,\pi_{\mathrm{SFT}}\big).
\tag{8.1}
$$

**KL 项是命门**：没有它模型钻 RM 的空子（**reward hacking**：生成 RM 爱看但人看是废话的输出），离参考分布越远 hack 越狠。

InstructGPT（Ouyang et al., 2022）是这条流水线的定形之作：它的标签策略（比排序而非写答案）、三阶段结构、KL 约束都被后续全部对齐工作继承；其正文给出的判例（1.3B 对齐模型的人类偏好评测胜过 175B 基座）同时定义了“对齐收益”的量级。方法谱系上，Christiano 等（2017）的“人类偏好 RL”证明了排序反馈可训出奖励，InstructGPT 把它工业化，两份文献是本节的源头。

## 8.2 工程痛点（DPO 出现的理由）

PPO 训练时**四个模型同时在显存**：策略、参考（算 KL）、RM、价值函数（critic），显存与流程双复杂；超参敏感、训练不稳（“炼丹深水区”）。**RM 的软肋**：它只是人类偏好的代理：标注不一致、分布外打分乱来、可被 hack：**RLHF 的天花板是 RM 的质量**。

## 8.3 数值演算示例

**排序损失的一步**：人对 (A, B, C) 的排序 A > B > C：RM 打分 $(1.2, 0.8, 0.3)$；Bradley-Terry：$\mathcal{L} = -\ln\sigma(s_A - s_B) - \ln\sigma(s_A - s_C) - \ln\sigma(s_B - s_C)$ = $-\ln\sigma(0.4) - \ln\sigma(0.9) - \ln\sigma(0.5) \approx 0.91 + 0.34 + 0.47 = 1.72$，拉大分差使损失趋零。**KL 的一步**：策略漂到与参考 KL = 5、$\beta = 0.1$，目标扣 0.5；reward 提升 0.3 但 KL 罚 0.5 → 净负：**KL 项否决了这次漂移**（防 hack 的数值形态）。**四模型显存账**：7B 策略 + 7B 参考 + 7B RM + 7B critic（各 FP16 + 优化器），约 4 × 7B × 16 字节/参数 ≈ **180GB+ 训练态**：DPO 砍一半的动机。

## 8.4 小结

RLHF 以排序标注教品味（BT 损失）、以 PPO 追高分（KL 拴缰绳），InstructGPT 的经典配方与“四模型炼丹”的工程痛点。下一节：把两步压成一步的 DPO：它的动机全部来自本节的两处痛点。

> **面试视角**：“RLHF 三阶段”是标准开场（SFT、RM、PPO），每阶段的作用一句话。深水题三个：“KL 项防什么”（reward hacking，§8.3 的数值形态：reward 升 0.3 但 KL 罚 0.5 即净负）；“为什么排序标注而非打分”（一致性：人对相对好坏的判断稳定，绝对分数没有校准）；“四个模型都是谁”（策略、参考、RM、价值函数，显存账 180GB+ 即 DPO 的动机）。Bradley-Terry 损失的手算（§8.3 的 1.72）出现在笔试里。

## 参考文献

1. Ouyang L, Wu J, Jiang X, et al. Training language models to follow instructions with human feedback[C]//Advances in Neural Information Processing Systems 35. New Orleans: Curran Associates, 2022: 27730-27744.
2. Christiano P F, Leike J, Brown T, et al. Deep reinforcement learning from human preferences[C]//Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017: 4299-4307.
3. Schulman J, Wolski F, Dhariwal P, et al. Proximal policy optimization algorithms[EB/OL]. (2017-07-20)[2026-12-22]. https://arxiv.org/abs/1707.06347.
