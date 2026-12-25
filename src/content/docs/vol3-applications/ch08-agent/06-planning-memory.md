---
title: 规划、记忆与反思
description: Agent 的三个内功——任务分解与动态重规划、记忆三层（短期/工作/长期）与 Context Engineering、反思完整链路的成本账——从能跑到跑得好
---

第 5 节的骨架让 Agent “能跑”；三个内功让它“跑得好”：**规划**管怎么拆任务、**记忆**管记得住什么、**反思**管干完自己挑毛病。

## 6.1 规划

**任务分解**：大目标 → 子任务树（带依赖的 DAG）——分解质量 = 推理能力的直接体现。**动态重规划**：执行反馈与计划冲突时**局部修正**（全部推倒太贵）：“计划赶不上变化”的工程答案。**清单外化**：todo list 写进上下文/文件：**模型看着清单干活比记在“心里”靠谱得多**（对齐第 5 卷第 2 章第 17 节“重要信息放开头”的布局直觉）。

## 6.2 记忆三层

**表 8-8　本节对照表**

| 层 | 实现 | 生命周期 | 内容 |
|---|---|---|---|
| 短期 | 对话上下文 | 单会话 | 当前任务的完整交互 |
| 工作 | 摘要/便签/状态文件 | 单任务 | 当前子任务的关键事实 |
| 长期 | 向量库/数据库 | 跨会话 | 用户偏好、历史结论 |

长期记忆的读写也是工具（memory.save/search）：**记忆检索就是 self-RAG**。

**Context Engineering**：窗口是稀缺资源：工具结果太长要摘要、历史要滚动压缩、无关分支要裁剪；**上下文腐烂**（长会话里早期约束被稀释）是 Agent 质量的隐形杀手。

**记忆的取舍**：什么都存 = 检索噪声：**只存“将来会用”的结论性事实**。

## 6.3 反思

反思机制的伪代码如下：

```text
生成 → 自我批判（按 rubric：对不对/全不全/合不合约束）
   → 修正 →（可选）再评一轮 → 交付
```

**本质**：把“草稿心态”变“工匠心态”；变体 Reflexion（失败经验写进记忆、下次带上）、双模型互评。**成本账**：反思让 token 翻 2–3 倍：**低风险任务别反思、高风险交付物才配**。

## 6.4 数值演算示例

**清单外化的账**：10 步任务（含 3 步条件分支）：心算版完成率 60%（漏分支 25%、顺序错 15%）；清单版 90%：**30 个点的“看着做”红利**。**Context Engineering 的一步**：工具返回 3000 token 的原始 JSON → 摘要成 300 token 的关键字段：本步省 2700；10 步累计省 2.7 万 token（上下文压力与成本双降）：**摘要的误删率要抽检**（1 次抽检 200 token，整体仍净省 90%+）。**反思的成本收益**：文案任务的 LLM 盲评分：直出 3.6/5、一改 4.3/5、两改 4.4/5：**一轮反思 +0.7、二轮只 +0.1**：一轮够用（成本 ×2）、两轮只在关键交付用（×3）。

## 6.5 小结

规划外化清单、遇变局部重规划；记忆三层各司其职、Context Engineering 管窗口卫生；反思一轮性价比最高。三件内功的共同本质：**把概率性的模型包成可控的流程**。下一节：多个 Agent 的组织学。

> **面试视角**：“规划为什么要外化”：把计划写成清单再逐步执行，模型对长程目标的忠实度靠外部脚手架。“记忆三层”：工作记忆（上下文窗口）、情景记忆（会话历史检索）、长期记忆（向量库的用户画像），各配存取机制。“Context Engineering 是什么”：窗口卫生学，什么进上下文、什么检索进来、何时压缩。“反思为什么只做一轮”：多轮反思的边际收益快速衰减，一轮自检性价比最高。

## 参考文献

1. Shinn N, Cassano F, Gopinath A, et al. Reflexion: language agents with verbal reinforcement learning[C]//Advances in Neural Information Processing Systems 36. New Orleans: Curran Associates, 2023: 8634-8652.
2. Park J S, O'Brien J, Cai C J, et al. Generative agents: interactive simulacra of human behavior[C]//Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology. San Francisco: ACM, 2023: 1-22.
3. Anthropic. Effective context engineering for AI agents[EB/OL]. (2025-09-15)[2026-12-22]. https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents.
