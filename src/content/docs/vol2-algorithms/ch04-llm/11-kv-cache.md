---
title: KV Cache
description: 自回归生成的重复计算病与缓存解——为什么只缓存 K/V 不缓存 Q、显存的公式与现场估算、prefill 与 decode 两阶段、MQA/GQA/MLA 三杠杆与 PagedAttention——推理优化的基础
---

自回归生成每步都要重读全部历史，把历史的 K、V **缓存起来免重算**，是推理提速的关键，也是长上下文显存的大头（第 3 章效率节的 LLM 特化）。

![图 4-3 推理的两大显存杠杆](./assets/kv-gqa.svg)

## 11.1 为什么只缓存 K/V

注意力里每个新 token 是 **query**，去查历史 token 的 K（索引）取 V（内容）；

**历史 token 的 Q 再也用不上**（它们当年问完了），所以只缓存 K、V。无缓存时每生成一个 token 对全序列重算 K/V（$O(n^2)$）；有缓存每步只算新 token 自己的一列。

**prefill**（首响，算全序列）与

**decode**（逐 token，增量）两阶段由此而来，这正是首 token 慢、后面快的原因。

## 11.2 显存的账

$$
\text{KV 显存} = 2 \times n_{\text{layer}} \times n_{\text{kv-head}} \times d_{\text{head}} \times L \times \text{batch} \times \text{bytes}.
\tag{11.1}
$$

7B 级（32 层、32 头、128 维、FP16）：**每 token 约 0.5MB**；32K 上下文单请求 16GB，**比模型权重还大**（长上下文的真正瓶颈在缓存不在权重）。工程换算要会现场心算（§11.4）。

## 11.3 三个架构级杠杆（图 4-3(b)）

**MQA**（多查询）：所有 Q 头共享一组 KV，缓存缩头数倍、质量伤。**GQA**（分组查询，LLaMA-2/3 采用）：Q 头分组、每组共享一组 KV，**质量近无损、缓存缩数倍，当代默认**。**MLA**（DeepSeek）：K/V 低秩压缩再按需解压，压得更狠、工程更复杂。**系统层**：PagedAttention（vLLM）把 KV 像操作系统页表一样分页管理，消灭碎片（连续预分配可浪费六到八成显存）、前缀缓存共享（system prompt 只算一次），同延迟下吞吐提升二到四倍；KV 量化（INT8/FP8）再砍一半。

## 11.4 数值演算示例

**7B 的现场估算**：$2 \times 32$ 层 $\times 32$ 头 $\times 128$ 维 $= 262{,}144$ 元素/token $\times 2$ 字节（FP16）$\approx 0.5$MB/token。**32K 上下文**：$32768 \times 0.5\text{MB} = 16\text{GB}$（单请求）；GQA 8 组（每 4 个 Q 头共享一组 KV，KV 头 32 → 8）→ 0.125MB/token → 32K 上下文 **4GB**，4 倍杠杆的算术。**prefill/decode 的时延**：prefill 一次算完 32K（几百 ms、算力密集）、decode 每步一列（几十 ms、带宽密集），**decode 的瓶颈是内存带宽**（每步读全部权重与缓存只算一个 token）。投机解码（第 13 节）与批处理（提高有效带宽利用率）都从这里出发。

## 11.5 小结

KV Cache 以“历史 K/V 留存”换生成提速，只缓 K/V 不缓 Q 的机制要一句话讲清；显存公式与 0.5MB/token 的现场估算是长上下文报价的底稿；GQA/MLA/PagedAttention/量化是四层杠杆（架构-系统-精度）。下一节讲权重侧的省法：量化。

> **面试视角**：“为什么只缓存 K/V 不缓存 Q”是本节第一题（历史 token 的 query 已用完，§11.1 的检索语义）。第二题“KV Cache 占多少显存”：现场推式 (11.1) 并报出 7B 级每 token 约 0.5MB、32K 上下文 16GB 的量级（比权重还大）。第三题“GQA 为什么近无损”：Q 头分组共享 KV，缓存缩数倍而质量基本保住（LLaMA-2/3 的选择）。系统级追问“PagedAttention 解决什么”：显存碎片与前缀共享（system prompt 只算一次），vLLM 吞吐的来源。首 token 慢后面快（prefill 对 decode）是体验层的现象解释题。

## 参考文献

1. Ainslie J, Lee-Thorp J, de Jong M, et al. GQA: training generalized multi-query transformer models from multi-head checkpoints[C]//Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing. Singapore: ACL, 2023: 4895-4901.
2. Kwon W, Li Z, Zhuang S, et al. Efficient memory management for large language model serving with PagedAttention[C]//Proceedings of the 29th Symposium on Operating Systems Principles. Dubrovnik: ACM, 2023: 611-626.
3. DeepSeek-AI. DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model（MLA）[EB/OL]. (2024-05-07)[2026-12-22]. https://arxiv.org/abs/2405.04434.
