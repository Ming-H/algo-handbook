---
title: KV Cache
description: 自回归生成的重复计算病与缓存解——为什么只缓存 K/V 不缓存 Q、显存的公式与现场估算、prefill 与 decode 两阶段、MQA/GQA/MLA 三杠杆与 PagedAttention——推理优化的地基
---

自回归生成每步都要重读全部历史——把历史的 K、V **缓存起来免重算**，是推理提速的关键，也是长上下文显存的大头（第 3 卷效率节的 LLM 特化）。

![图 4-3 推理的两大显存杠杆](./assets/kv-gqa.svg)

## 11.1 为什么只缓存 K/V

注意力里每个新 token 是 **query**，去查历史 token 的 K（索引）取 V（内容）——**历史 token 的 Q 再也用不上**（它们当年问完了），所以只缓存 K、V。无缓存时每生成一个 token 对全序列重算 K/V（$O(n^2)$）；有缓存每步只算新 token 自己的一列——**prefill**（首响，算全序列）与 **decode**（逐 token，增量）两阶段由此而来——首 token 慢、后面快的原因。

## 11.2 显存的账

$$
\text{KV 显存} = 2 \times n_{\text{layer}} \times n_{\text{kv-head}} \times d_{\text{head}} \times L \times \text{batch} \times \text{bytes}.
\tag{11.1}
$$

7B 级（32 层、32 头、128 维、FP16）：**每 token 约 0.5MB**——32K 上下文单请求 16GB，**比模型权重还大**（长上下文的真正瓶颈在缓存不在权重）。工程换算要会现场心算（§11.4）。

## 11.3 三个架构级杠杆（图 4-3(b)）

**MQA**（多查询）：所有 Q 头共享一组 KV——缓存缩头数倍、质量伤。**GQA**（分组查询，LLaMA-2/3 采用）：Q 头分组、每组共享一组 KV——**质量近无损、缓存缩数倍，当代默认**。**MLA**（DeepSeek）：K/V 低秩压缩再按需解压——压得更狠、工程更复杂。**系统层**：PagedAttention（vLLM）把 KV 像操作系统页表一样分页管理——消灭碎片、前缀缓存共享（system prompt 只算一次）；KV 量化（INT8/FP8）再砍一半。

## 11.4 数值演算示例

**7B 的现场估算**：$2 \times 32$ 层 $\times 32$ 头 $\times 128$ 维 $= 262{,}144$ 元素/token $\times 2$ 字节（FP16）$\approx 0.5$MB/token。**32K 上下文**：$32768 \times 0.5\text{MB} = 16\text{GB}$（单请求）；GQA 8 组（4 头共享）→ 4MB/32K→**2GB**——8 倍杠杆的算术。**prefill/decode 的时延**：prefill 一次算完 32K（几百 ms、算力密集）、decode 每步一列（几十 ms、带宽密集）——**decode 的瓶颈是内存带宽**（每步读全部权重与缓存只算一个 token）——投机解码（第 13 节）与批处理（提高有效带宽利用率）都从这里出发。

## 11.5 小结

KV Cache 以"历史 K/V 留存"换生成提速，只缓 K/V 不缓 Q 的机制要一句话讲清；显存公式与 0.5MB/token 的现场估算是长上下文报价的底稿；GQA/MLA/PagedAttention/量化是四层杠杆（架构-系统-精度）。下一节讲权重侧的省法：量化。

## 习题

1. 推导式 (11.1) 并为 70B（80 层、64 头 GQA×8、128 维、FP16）估算单 token KV 与 128K 上下文的总量。
2. 实现 decode 一步的显存与计算量分析：说明为何 decode 是带宽瓶颈（算术强度 < 1）而 prefill 是算力瓶颈。
3. GQA 的头数配比实验：共享组数从 MQA(1) 扫到 MHA(等头)，画质量-显存曲线并找拐点。
4. PagedAttention 的碎片分析：模拟定长分配 vs 分页分配的显存利用率随并发数的变化；前缀缓存的命中收益估算。
5. KV 量化的精度实验：FP16/INT8/INT4 缓存下的困惑度与长文检索（needle）任务对比。
6. 实践题：部署一个 7B 模型并测算各组件显存（权重/KV/激活）随 batch 与上下文的变化，输出容量规划表。

## 参考文献

1. Ainslie, J., et al. GQA. EMNLP 2023.
2. Kwon, W., et al. PagedAttention / vLLM. SOSP 2023.
3. DeepSeek-V2 技术报告（MLA）. 2024.
