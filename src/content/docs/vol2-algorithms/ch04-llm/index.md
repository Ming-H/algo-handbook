---
title: 第4章 大模型原理
description: 懂模型——Tokenizer、预训练、对齐、推理优化，Transformer之后的全部故事
---

# 第4章 大模型原理

第3章止步于Transformer结构本身，这一章讲它之后的事。边界先划清：**本章讲"模型本身"（怎么训、怎么对齐、怎么跑得快），一切"用模型"的内容（Prompt/RAG/Agent）在第8章**。

- **原理篇**：Tokenizer → 预训练范式 → Scaling Law与涌现 → 位置编码演化 → 长上下文。"模型是什么、为什么大就是强"
- **对齐篇**：SFT → PEFT/LoRA → RLHF → DPO。从基座到能用的对话模型中间的全部工序
- **推理篇**：解码策略 → KV Cache → 量化 → 蒸馏与投机解码 → 评测基准。部署侧的钱和速度都在这

## 面试怎么考

大模型方向的面试有个明显分水岭：应用岗考**对齐篇+推理篇**为主（怎么微调、怎么省显存、解码参数怎么调），算法岗才会深挖**原理篇**。按目标岗位分配精力：

- 应用/FDE方向：LoRA、RLHF vs DPO、KV Cache、量化——四个必考
- 算法方向：加考位置编码、Scaling Law、长上下文的复杂度账

## 配套资源

| 资源 | 用法 |
|---|---|
| wdndev/llm_interview_note | 结构最全的中文题库，按专题刷 |
| MisterBooo/llm-interview-questions | 100题配SVG图解，适合建直觉 |
| km1994/LLMs_interview_notes | 老牌题库，模型体系部分好 |
| 论文 | GPT-2/3、LoRA、DPO、InstructGPT四篇读懂主线 |

## 和其他章的接口

- 第3章的Transformer卡是本章前置（QKV、多头、Pre-Norm）
- 量化/蒸馏的朴素版在第3章效率卡，这里讲大模型特有的GPTQ/AWQ
- 本章的SFT/LoRA结论会在第8章"落地篇"被引用（什么时候该微调、什么时候Prompt就够）
