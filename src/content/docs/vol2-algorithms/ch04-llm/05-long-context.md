---
title: 长上下文
description: O(n²)的账怎么算——稀疏/滑窗/线性注意力、FlashAttention、lost in the middle
---

# 长上下文

> 一句话：self-attention的计算和显存都是序列长度的平方级——长上下文的全部战争就是打这颗平方。

## 直觉解释

开会时每个人和每个人都要握手：10个人45次握手，100个人4950次——人数翻10倍握手翻100倍。注意力就是全员握手，上下文从4K到128K，平方项涨了1024倍。省握手的思路只有两类：**别所有人都握**（稀疏化）或**换一种不用握手的沟通方式**（线性化）。

## 核心内容

**先算清账**：序列长度n、隐藏维d，self-attention计算量 $O(n^2 d)$、显存 $O(n^2)$（注意力矩阵）+ $O(nd)$（激活）。n=128K时平方项是天文数字——这就是为什么"支持128K"需要专门的技术。

**FlashAttention（必会，但别归类错）**：**不改数学，改IO**——把注意力计算切块搬进SRAM（快内存），用在线softmax避免读回 $n^2$ 的中间矩阵。显存从 $O(n^2)$ 降到近似 $O(n)$，速度2-4倍，**结果和标准注意力数值等价**。它是工程优化不是近似算法——面试归类错是重灾区。

**近似/稀疏路线**（动数学）：

- 滑窗注意力（Longformer/ Mistral）：只看左右w个邻居，$O(nw)$；配合"分层扩窗"让少数token看全局
- 稀疏模式：strided/块状（BigBird）
- 线性注意力家族（Performer/线性Transformer/RWKV/Mamba状态空间）：把softmax(QK)V改写成核近似或递归形式，$O(n)$——数学上漂亮，实践中追赶RoPE+Flash的速度和质量花了很久，Mamba/混合架构（Jamba类）是近期代表

**推理侧的另一半账**：KV Cache随上下文线性膨胀（下一张卡），128K请求的显存大头不是模型是缓存——GQA/MQA和PagedAttention都是为这来的。

**lost in the middle**：长上下文"能用"≠"用好"——信息放中间，检索准确率显著掉两头高中间低。工程对策：重要信息放开头结尾、RAG把长文切块检索（第8章展开）、评测要看needle-in-haystack不是只看窗口数字。

## 面试怎么问

- 注意力的复杂度？为什么是平方？→ n²d计算+n²显存，全员对全员打分
- FlashAttention为什么快？它是近似算法吗？→ IO重排+在线softmax；**不是**，数值等价
- 长上下文的方案分几类？→ 稀疏/滑窗（少握）、线性/SSM（不握）、工程侧Flash+KV Cache优化
- 什么是lost in the middle？→ 中间信息检索率掉，两头高中间低

## 常见坑

- FlashAttention答成"近似注意力"——当场露馅，它是精确的显存/IO优化
- 只会说"支持128K"不知道背后至少叠了RoPE外推+Flash+GQA+Paged四层技术

## 延伸

- 长上下文的推理显存：[KV Cache](/vol2-algorithms/ch04-llm/11-kv-cache/)
- 位置编码外推：[上一张卡](/vol2-algorithms/ch04-llm/04-position-encoding/)
- RAG与长文本的分工：第8章应用篇
