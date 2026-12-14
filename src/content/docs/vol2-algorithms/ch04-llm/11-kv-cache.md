---
title: KV Cache
description: 生成快的原因和显存的大头——缓存什么、多大账、MQA/GQA/MLA怎么省
---

# KV Cache

> 一句话：自回归生成每步都要重看全部历史——把历史的K、V缓存起来免重算，这是推理提速的关键，也是长上下文显存的大头。

## 直觉解释

逐字写小说，每写一个字都要把前面全文重读一遍才动笔——蠢。把读过的段落**摘抄在案头**（缓存K/V），每写一个新字只需要：老内容查摘抄 + 新字算一次。摘抄本越写越厚，占的桌面（显存）线性增长——这就是KV Cache的全部矛盾。

## 核心内容

**为什么只有K和V**：注意力里每个新token是query，去查所有老token的K（索引）取V（内容）——老token的Q再也用不上（它们当年问完了），所以**只缓存K、V不缓存Q**。

**省了多少**：无缓存时每生成一个token要对全序列重算K、V——复杂度 $O(n^2)$ 级；有缓存每步只算新token自己的一列，整体降到线性。prefill（首响）+ decode（逐token）两阶段由此而来。

**显存的账（要会现场算）**：

$$
\text{KV显存} = 2 \times n_{layers} \times n_{kv heads} \times d_{head} \times L \times batch \times bytes
$$

以7B级（32层、32头、128维、FP16）为例：**每token约0.5MB**——32K上下文单条请求就是16GB，比模型权重还大。长上下文的真正瓶颈在这不在权重。

**省KV的三个招（架构层）**：

- **MQA**（多查询）：所有Q头共享**一组**K/V头——KV缩小h倍，但质量伤
- **GQA**（分组查询，LLaMA-2/3采用）：Q头分组，每组共享一组K/V——质量几乎不损、KV缩小数倍，**当前默认**
- **MLA**（DeepSeek）：K/V低秩压缩再按需解压——压得更狠，工程复杂

**系统层**：PagedAttention（vLLM）把KV像操作系统页表一样分页管理——消灭显存碎片、并发请求共享前缀缓存（prefix caching：system prompt只算一次）。

**和量化的联动**：KV Cache本身也能量化到INT8/FP8——大头再砍一半，几乎无感损失。

## 面试怎么问

- 为什么缓存K/V不缓存Q？→ 新token是query去查历史；历史token的Q不再用
- KV Cache占多少显存？现场估？→ 公式+每token约0.5MB量级的直觉（7B/FP16）
- MQA/GQA/MLA分别怎么省？→ 全共享/分组共享/低秩压缩
- 首token慢、后面快，为什么？→ prefill算全序列 vs decode每步增量
- prefix caching是什么？→ 相同前缀的KV复用，system prompt只算一次

## 常见坑

- 把KV Cache说成"缓存模型权重"——缓存的是**激活**（历史token的K/V矩阵）
- 算显存只算模型不算KV——长上下文场景KV是大头，报价和容量规划都栽在这

## 延伸

- 前置：[长上下文](/vol2-algorithms/ch04-llm/05-long-context/)的平方账
- 权重侧的省法：[量化](/vol2-algorithms/ch04-llm/12-quantization/)
- vLLM类推理引擎的工程全景：第8章落地篇
