---
title: 第4章 大模型原理
description: Transformer 之后的全部故事——原理五节、对齐四节、推理六节，从"懂模型"出发
---

第 3 章止步于 Transformer 结构；本章讲它之后的全部故事。**边界先划清：本章讲"模型本身"（怎么训、怎么对齐、怎么跑得快），一切"用模型"的内容（Prompt/RAG/Agent）在第 8 章。**

## 原理篇（§1–§5）

- **§1 Tokenizer** — BPE 频率合并、词表权衡、中文与数字的账——模型的输入边界
- **§2 预训练范式** — MLM vs CLM 的路线之战；GPT 胜出的三条理由（数据无上限/任务即生成/ICL 涌现）
- **§3 Scaling Law 与涌现** — Kaplan 与 Chinchilla 的配方之争、涌现的争议
- **§4 位置编码演化** — 正弦 → 可学习 → RoPE（现代标配）与外推技巧
- **§5 长上下文** — $O(n^2)$ 之战：FlashAttention（IO 优化非近似）、稀疏/线性路线、lost in the middle

## 对齐篇（§6–§9）

- **§6 SFT 与指令微调** — 从续写机器到听话助手；灾难性遗忘的三味药
- **§7 PEFT 与 LoRA** — 低秩旁路（$W_0 + BA$、B 零初始化）、QLoRA 的单卡微调
- **§8 RLHF** — 三阶段（SPT→RM→PPO）、KL 项防 reward hacking、四模型显存
- **§9 DPO 与对齐新路线** — 闭式改写（等价非近似）、GRPO 砍 critic、RLVR 可验证奖励

## 推理篇（§10–§15）

- **§10 解码策略** — 温度/top-k/top-p 的几何、beam vs 采样、T=0 仍随机的浮点原因
- **§11 KV Cache** — 只缓 K/V 的机制、显存公式与现场估算、GQA/MLA/PagedAttention
- **§12 量化** — PTQ/QAT、GPTQ/AWQ、INT4 的体感
- **§13 蒸馏与投机解码** — 软标签的暗知识、验证式加速（分布不变保证）
- **§14 评测基准** — PPL/MMLU 族、污染检测、LLM-as-judge 的三偏差
- **§15 分布式训练** — DDP → ZeRO 三级 → 3D 并行（TP 机内/PP 跨机/DP 外层）、Adam 的 16 字节账

## 阅读方式

| 目标岗位 | 重点节 |
|---|---|
| 应用/FDE 岗 | 对齐篇 + 推理篇（LoRA / RLHF-DPO / KV Cache / 量化）为必考 |
| 算法岗 | 加考原理篇（位置编码 / Scaling / 长上下文的复杂度账） |

## 与其他各卷的接口

第 3 章的 Transformer 是前置（QKV/多头/Pre-Norm）；Prompt/RAG/Agent 全在第 8 章；本章的推理优化结论被第 8 章"生产化"直接引用。

## 配套资源

| 资源 | 用法 |
|---|---|
| wdndev/llm_interview_note | 结构最全的中文题库 |
| MisterBooo/llm-interview-questions | 100 题 + SVG 图解 |
| GPT-2/3、LoRA、DPO、InstructGPT 四篇原文 | 主线的原始叙述 |
