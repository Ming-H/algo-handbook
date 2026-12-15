---
title: Spark 性能优化
description: 批处理性能圣经——RDD 血统与 Stage 划分（宽依赖为界）、Shuffle 的写盘拉取双重代价与五类替代、开发九式、资源七参数、倾斜六连解——一切调优围绕 Shuffle
---

# 18 Spark 性能优化

工厂流水线：**Transformation** 是设计图纸（懒执行）、**Action** 是按下启动键。**宽依赖 = 物料要在车间间转运**（shuffle）；窄依赖 = 本车间内加工——**转运是瓶颈，一切调优都在减少转运**。

## 18.1 概念三件套

**RDD 与血统**：不可变分布式数据集 + 血统（lineage）容错。**Transformation vs Action**：map/filter 懒执行；reduce/count/save 触发——**一个 Action 一个 Job**。**窄/宽依赖定 Stage**：map/union 窄（子分区依赖单父）；groupByKey/join/distinct 宽（shuffle 边界 = stage 边界）。Task 数 = 分区数；`repartition` 引发 shuffle、`coalesce` 只减不增免 shuffle（filter 后收紧用 coalesce）。

## 18.2 开发九式与资源七参数

**前五式**（背会即赢）：避免重复建 RDD；复用 + **persist**（多次使用必缓存——**action 前释放则白缓存**）；**避免 shuffle 类算子**（reduceByKey 的 map 端预聚合 vs groupByKey 的裸拉取）；高性能算子（mapPartitions 防 OOM 权衡 / foreachPartition 复用连接 / repartitionAndSortWithinPartitions）；**广播大变量**（每 executor 一份 vs 每 task 一份）。

**七参数**（实操值）：`num-executors` 50–100；`executor-memory` 4–8g；`executor-cores` 2–4；`spark.default.parallelism` = num-executors × executor-cores × 2~3；`storage.memoryFraction` 0.6；`shuffle.memoryFraction` 0.2。

## 18.3 倾斜六连解

定位（某 task 奇慢/溢出/countByKey 采样）→ 六连：Hive 预处理、过滤异常 key、**提高 shuffle 并行度**、**加盐两阶段聚合**（随机前缀局部聚合 → 去前缀全局聚合）、reduce join 转 map join（广播小表）、随机前缀 + 扩容 RDD join。

## 18.4 数值演算与坑

**Stage 的一次划分**：`map → filter → groupByKey → map → reduce`——groupByKey 是唯一宽依赖——**两个 stage**（map/filter 一个、之后一个）。**预聚合的账**：1 亿条数据 groupByKey——每条全量拉到 reducer（$O(n)$ 网络）；reduceByKey 先本地聚合——**每个 key 每节点只传一条**（网络量降两三个数量级）。**broadcast 的账**：100MB 变量、500 task——默认每 task 一份（50GB 总内存需求）；广播后每 executor（50 个）一份（5GB）——**10 倍压缩**。**坑**：cache 了没 materialize 就 unpersist（白缓存——cache 之后要跟一个 action）；小表 join 默认策略不广播（全量 shuffle）。

## 18.5 小结

血统与 Stage 的懒执行框架；shuffle 是写盘 + 网络的双重代价（一切调优的原点）；九式五条 + 七参数 + 倾斜六连 = 手撕 Spark 调优的全部骨架。第 1 章至此收束——笔试第一环节的弹药全部就位。

## 习题

1. 手画血统图并划分 Stage（含 union 与 join 的混合 DAG）；标注每个 stage 的分区数。
2. reduceByKey vs groupByKey 的网络量对比实验（模拟数据实测传输字节数）；map 端聚合的收益量化。
3. 持久化的级别选择（MEMORY_ONLY vs MEMORY_AND_DISK vs 序列化）与 spill 的触发条件。
4. 倾斜六连的适用矩阵：每种解法的触发条件、代价与相互组合——写出决策树。
5. 资源参数的调优实验：扫 executor-cores（1/2/4）与 parallelism 的联合网格——找吞吐拐点。
6. 实践题：为日常 Spark 任务建性能档案——血统图、shuffle 量、倾斜诊断与六连应用记录、优化前后时长账本。

## 参考文献

1. 《Spark 性能调优实战》.
2. drafts/14（本地底稿）.
