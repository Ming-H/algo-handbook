---
title: 长上下文
description: 平方复杂度的三线战争——FlashAttention 的 IO 优化（非近似）、稀疏/滑窗/线性/Mamba 的结构路线、KV Cache 的另一半账、lost in the middle——128K 的技术底座
---

# 5 长上下文

self-attention 的计算与显存都是 $O(n^2)$（第 3 卷已立账）——上下文从 4K 到 128K，平方项涨 1024 倍。**三线战争**：IO 优化（FlashAttention）、结构近似（稀疏/线性）、缓存治理（第 11 节 KV Cache 的另一半）。

## 5.1 FlashAttention：不改数学的 IO 手术

分块把注意力计算搬进 SRAM（快内存）、**在线 softmax** 免读写 $n^2$ 的中间矩阵——显存从 $O(n^2)$ 降到近似 $O(n)$、速度 2–4 倍、**结果与标准注意力数值等价**。它是工程优化**不是近似算法**——面试归类错是重灾区。算力 $O(n^2d)$ 未变——治显存与带宽、不治计算总量。

## 5.2 结构路线：动数学的

**滑窗**（Longformer/Mistral）：只看左右 $w$ 邻居，$O(nw)$；分层扩窗让少数 token 看全局。**稀疏**：strided/块状（BigBird）。**线性注意力家族**（Performer/RWKV/Mamba 状态空间）：核近似或递归形式 $O(n)$——数学漂亮、追赶 RoPE+Flash 的质量和速度花了很久；Mamba/混合架构是近期代表。**选型**：主流仍走"RoPE 外推 + Flash + GQA + PagedAttention"的组合——结构近似是备选而非默认。

## 5.3 KV Cache 的另一半与 lost in the middle

第 11 节立了缓存的账（每 token 0.5MB 级）——128K 请求的显存大头不是模型是缓存。**lost in the middle**：长上下文"能用"≠"用好"——信息放中间、检索准确率**两头高中间低**。对策：重要信息放开头结尾、RAG 分块检索（第 8 章）、评测看 needle-in-haystack 不只看窗口数字。

## 5.4 数值演算示例

**平方的账**：4K → 128K：注意力 FLOPs $n^2d$ 涨 1024 倍；Flash 后显存从 $128\text{K}^2 \times 2$ 字节（32GB+ 纯中间矩阵）降到 $O(n)$（几 MB）——**等价优化的量级收益**。**在线 softmax 的一步**：两块的局部 max $(5, 3)$ 与局部和 $(e^5{+}..., e^3{+}...)$——全局 max = 5，第二块的和按 $e^{3-5}$ 重缩放后合并——**数值不变的增量合并**（习题 2 的完整推导）。**lost in the middle 的数值**：needle 在位 1/位 64/位 128 的检出率 $(95\%, 71\%, 88\%)$——U 形曲线；信息前置后 $(95\%, 88\%, 93\%)$——**位置策略的免费收益**。

## 5.5 小结

长上下文 = 位置外推（第 4 节 RoPE）+ IO 等价优化（Flash）+ 缓存治理（GQA/Paged）+ 结构备选（Mamba 系）；lost in the middle 提醒窗口数字不等于检索质量。原理篇（§1–§5）至此闭环——下一节进入对齐篇：从基座到能用的对话模型。

## 习题

1. 实现在线 softmax 的分块合并（数值与整体 softmax 对拍到 1e-6），并推导两块与多块的统一递推式。
2. 说明 FlashAttention 的 tiling 策略与 SRAM 容量的关系：块大小选择的约束（放得下 K/V 块与中间结果）。
3. 滑窗注意力的 receptive field 分析：两层滑窗 $w$ 与一层 $2w$ 的等价条件；"分层扩窗"的全局视野配置。
4. 线性注意力的表达能力实验：构造"需要精确回看任意远位置"的任务（倒数词计数），对比 softmax/线性/Mamba 的准确率差距。
5. needle-in-haystack 的复现与改进：位置 × 干扰物数量的二维热图；测试"重要信息前置/结尾"与 RAG 分块两种策略的检出率提升。
6. 实践题：为一个 7B 模型从 4K 扩到 32K——组合 NTK-aware 缩放 + Flash + GQA，报告外推后的困惑度曲线与 needle 检出率。

## 参考文献

1. Dao, T., et al. FlashAttention. NeurIPS 2022；FlashAttention-2. 2023.
2. Child, R., et al. Generating Long Sequences with Sparse Transformers. 2019.
3. Liu, N., et al. Lost in the Middle. TACL 2024；Gu, A., Dao, T. Mamba. 2023.
