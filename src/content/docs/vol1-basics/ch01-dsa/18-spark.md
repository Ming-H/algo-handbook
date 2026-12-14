---
title: Spark性能优化
description: RDD血统、Shuffle七宗罪、资源参数——批处理的性能圣经
---

# Spark性能优化

> 一句话：Spark的一切调优围绕**Shuffle**（跨节点按key重分发数据）——能免则免（map端预聚合/broadcast）、避不了就治倾斜；资源参数是最后一层的杠杆。

## 直觉解释

工厂流水线： Transformation（设计图纸——懒执行不真干）和 Action（按下启动键——真生产）。**宽依赖=物料要在车间间转运**（shuffle），窄依赖=本车间内加工——转运是瓶颈，一切调优都在减少转运。

## 核心内容

**概念三件套（原理题）**：

- **RDD**：不可变分布式数据集+血统（lineage）——容错靠重算血统
- **Transformation vs Action**：map/filter懒执行；reduce/count/save触发真算——**一个Action一个Job**（action前的链子这时才执行）
- **窄/宽依赖定Stage**：map/union窄（子分区依赖单父）；groupByKey/join/distinct宽（**shuffle边界=stage边界**）
- Task数=分区数；**repartition引发shuffle，coalesce只减不增且免shuffle**（filter后收紧分区用coalesce）

**开发调优九式（背前五条就够）**：

1. 避免创建重复RDD（同一源读多次=浪费）
2. 复用同一RDD+**持久化**（多次使用的persist/cache——**action前释放则白缓存**的坑）
3. **尽量避免shuffle类算子**：reduceByKey代替groupByKey（**map端预聚合**——本车间先打包再转运，量级骤降）
4. 高性能算子替换：mapPartitions（分区级一次初始化，防OOM要掂量）、foreachPartition（数据库连接复用）、repartitionAndSortWithinPartitions（排序+重分区一步）
5. **广播大变量**（broadcast）——每executor一份代替每task一份
6. 用Kryo序列化（比Java默认快约10倍）
7. 优化数据结构（原始类型、避免装箱、字符串过大用数组）

**数据倾斜专题（Hive卡的Spark版，逻辑同源）**：

- 定位：某task奇慢/内存溢出/看key分布（`countByKey`采样）
- 六连解：hive etl预处理 / 过滤异常key / **提高shuffle并行度**（`spark.default.parallelism`）/ 两阶段聚合（**加盐**：随机前缀局部聚合→去前缀全局聚合）/ **reduce join转map join**（broadcast小表）/ 采样倾斜key拆分join再union

**资源调优七参数（实操值背下来）**：

```
num-executors:        50-100个
executor-memory:      4-8g
executor-cores:       2-4
spark.default.parallelism: num-executors × executor-cores × 2~3
spark.storage.memoryFraction:   0.6（缓存占比）
spark.shuffle.memoryFraction:   0.2（shuffle聚合占比）
```

**Shuffle的原理一句话**（深问用）：上游task写磁盘文件（按key哈希分区），下游task拉取自己分区——**写盘+网络拉取**双重代价，这就是"避shuffle如避债"的原因。

## 面试怎么问

- Transformation和Action的区别？（懒执行链+触发点；一个Action一个Job）
- Stage怎么划分？（宽依赖是stage边界——shuffle定档）
- reduceByKey为什么比groupByKey好？（map端预聚合——转运前先打包）
- Spark数据倾斜怎么治？（六连——加盐两阶段聚合是亮点项）
- persist的坑？（action前unpersist=从没缓存过；cache是persist的内存版糖）

## 常见坑

- cache了但没materialize就释放——白cache（**cache之后要跟一个action**才算数）
- 小表join用默认策略——没broadcast就是全量shuffle，倾斜+慢双重打击

## 延伸

- 倾斜的SQL版：[Hive调优](/vol1-basics/ch01-dsa/17-hive/)
- 资源调优的下游（特征工程日级任务）：[第6章·广告特征工程](/vol3-applications/ch06-ads-rec/20-features/)
