---
title: 第8章 LLM应用与Agent
description: 用模型——Prompt、RAG、Function Calling、MCP、多Agent、生产化，从原理到落地的最后一公里
---

# 第8章 LLM应用与Agent

第4章讲"懂模型"，这章讲"**用模型**"——把大模型变成能干活的系统。这是作者当前的主场：三个生产级LLM项目的经验教训都沉淀在这一章。

四篇结构：

- **应用篇**：Prompt工程 → RAG全链路 → 结构化输出与Function Calling → MCP与工具生态。单模型能力放大的四件套
- **Agent篇**：Agent范式与ReAct → 规划记忆反思 → 多Agent协作（LangGraph） → Agentic RAG。从"回答问题"到"完成任务"
- **落地篇**：大小模型协同 → 评测与护栏 → 生产化踩坑 → 案例复盘。真金白银换来的工程学
- **岗位篇**：Agent工程师的能力矩阵——面试和招聘双向视角

## 面试怎么考

Agent/FDE岗的三层考核（对齐agent-interview-hub的题库结构）：

1. **概念层**：ReAct和Plan-and-Execute的区别？MCP解决什么？
2. **设计层**：给你一个"智能客服"需求，架构怎么搭？（工具怎么定义、记忆怎么分层、失败怎么兜底）
3. **实战层**：幻觉怎么压？成本怎么降？你的项目里最难的坑？（**这层是FDE岗的决胜局**）

第3层几乎全部来自落地篇——每个坑都有对应的血泪。

## 素材与参考

| 资源 | 用法 |
|---|---|
| agent-interview-hub（本地） | 300+题的题池，通用知识35篇是骨架参考 |
| 火山方舟面试准备（本地） | JD拆解和项目叙述模板 |
| GrowthPilot/SmartSales开源项目 | 案例素材（可公开引用） |
| Anthropic/OpenAI官方文档 | MCP和Function Calling的一手定义 |

## 对外口径

案例复盘卡全部模糊化：不点名平台、不写具体触达手法，只讲架构和方法论。

## 和第4章的分界线

第4章：Tokenizer/预训练/对齐/推理优化（模型本身）。本章：Prompt/RAG/Agent（用模型搭系统）——两章互相引用但不重叠。
