---
title: MCP与工具生态
description: Model Context Protocol——工具接入的USB-C标准，一次接入处处可用
---

# MCP与工具生态

> 一句话：MCP是Anthropic开源的模型-工具连接标准协议——把"N个模型×M个工具"的N×M对接问题变成N+M——工具写一次，所有支持MCP的模型/客户端都能用。

## 直觉解释

USB-C出现前的充电线：每个手机一根专用线（每对模型-工具一个私有集成）。MCP定义了统一的插头标准：**工具方实现一次MCP Server，模型方实现一次MCP Client，即插即用**——工具生态从"专线时代"进入"标准接口时代"。

## 核心内容

**架构三件套**：

- **MCP Server**：工具/数据源的标准化封装——暴露三类原语：**Tools**（可调用的函数）、**Resources**（可读取的数据）、**Prompts**（预置的提示模板）
- **MCP Client**：宿主应用（IDE/聊天客户端/Agent框架）里的协议端——负责发现、路由、执行
- **传输层**：stdio（本地进程）/ HTTP+SSE（远程服务）——工具可以本地跑也可以云上跑

**解决的三件历史遗留**：

1. **M×N集成爆炸**→ N+M：标准协议解耦
2. **工具发现自动化**：客户端动态发现服务器提供什么工具（不用硬编码）
3. **上下文供给标准化**：不止函数，数据（Resources）和模板（Prompts）也进了协议——"Context"的完整管道

**和Function Calling的关系（必考辨析）**：**不替代，是分层**——Function Calling是**模型能力**（模型会填工具调用单）；MCP是**工程协议**（工具怎么被发现、描述、传输、执行）。类比：会写字（FC）和邮政编码标准（MCP）。

**MCP的三类典型Server**：数据库/检索类（查数）、文件系统/开发工具类（IDE集成——Cursor/Claude Code的核心扩展机制）、业务系统类（CRM/工单）。

**生态现状与风险（2026视角）**：

- 已成事实标准（OpenAI/Google相继兼容），工具市场随协议繁荣
- 风险面：**第三方Server的供应链安全**（恶意工具描述=提示注入面）、权限粒度、Server质量参差——**接入前审计+最小权限+沙箱执行**是三条铁律
- 选型现实：内部工具集成上MCP（一次投入长期复用），一次性脚本不值得

**一句话定位**：MCP让Agent的"手"可以插拔——**生态位等价于 Agent 时代的API网关标准**。

## 面试怎么问

- MCP解决什么问题？→ M×N集成变N+M；工具发现和上下文供给标准化
- MCP和Function Calling的区别？→ 协议（工程层）vs 能力（模型层），互补不替代
- MCP Server的三类原语？→ Tools/Resources/Prompts
- MCP的安全风险？→ 供应链（恶意server/工具描述注入）；审计+最小权限+沙箱
- 什么时候该封装成MCP Server？→ 多客户端复用的工具才值得——一次性集成别过度工程

## 常见坑

- 把MCP当"更好的Function Calling"——层次搞混是这道题的一票否决点
- 无审计接入第三方Server——工具描述本身就是提示注入的载体

## 延伸

- 底层机制：[结构化输出与Function Calling](/vol3-applications/ch08-agent/03-function-calling/)
- 安全的系统化：[评测与护栏](/vol3-applications/ch08-agent/08-evaluation-guardrails/)
