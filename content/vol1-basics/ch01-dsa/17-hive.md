---
title: Hive调优
description: 数据倾斜、参数、分桶分区——离线数仓的日常维护手册
---

# Hive调优

> 一句话：Hive调优的八成话题是**数据倾斜**（某个key把一个reducer撑爆）——打散key、map端预聚合、大小表mapjoin三板斧；两成是参数和分区。

## 直觉解释

搬家公司的货车按房间分车：大部分房间一个箱子，但有个房间塞了一万件——**所有车都到了，就这辆还在装**（某个reduce跑了3小时，其他的3分钟就完了）。数据倾斜就是key分布的"贫富悬殊"，调优=扶贫或分户。

## 核心内容

**数据倾斜的原因四连**：key分布不均（业务固有——大V的数据量）/ 业务逻辑造成（空值都路由到一个reducer）/ 建表没分好（该分区的没分区）/ SQL写法（distinct、大表join的空key）。

**三板斧（按代价从低到高）**：

1. **参数开关**（一行代码的事）：
   - `hive.map.aggr=true`（map端部分聚合）
   - `hive.groupby.skewindata=true`（**两个MR job**：第一个随机打散key聚合做样本，第二个按结果均匀分发——group by倾斜的官方解）
2. **SQL改写**：
   - **空key打散**：`空key → concat(rand(), 随机串)` 分散到多个reducer（join前处理，输出无影响的场景）
   - **大小表join**：小表先进内存=**mapjoin**（`/*+ MAPJOIN(small) */`提示或自动触发）——**没有shuffle就没有倾斜**
   - **count distinct巨量同值**：先`group by`去重再count——两步替代一步的倾斜
3. **建表侧**：**分区**（按dt/城市——where裁剪不扫全表）、**分桶**（按key哈希分文件，配合抽样和mapjoin）

**sort by / order by / distribute by / cluster by（辨析必考）**：

- `order by`：全局排序——**单reducer**（大表上用=自造倾斜）
- `sort by`：每个reducer内排序（局部有序）
- `distribute by`：指定字段分发到reducer（和sort by配合：先distribute后sort）
- `cluster by` = distribute by + sort by**同字段**

**内部表vs外部表**：内部表删表删数据（Hive托管）、外部表只删元数据——**共享数据用外部表**（安全+多团队复用）。

**文件格式与压缩**：TextFile（默认行存）→ **ORC/Parquet（列存+压缩，分析查询的事实标准**——读列少时IO数量级下降）。

**优化清单速查（笔试/面试报菜名）**：fetch抓取（`hive.fetch.task.conversion=more`，全局查/limit不跑MR）/ 小文件合并（CombineHiveInputFormat）/ 本地模式（小数据单机跑）/ 并行执行（无依赖stage并行`hive.exec.parallel=true`）/ JVM重用 / 动态分区（insert时自动分区，nostrict模式）/ map和reduce数调优。

**UDF三件套**：UDF一进一出 / UDAF多进一出（聚合）/ UDTF一进多出（explode）。

## 面试怎么问

- 什么是数据倾斜？怎么发现？（某个task异常慢/内存溢出——看job的task耗时分布）
- 倾斜的解法报一套？→ 参数/SQL三板斧成套答
- order by为什么慢？替代方案？（单reducer；distribute+sort局部序）
- 内部表外部表？什么时候用外部？（数据共享/安全）
- 为什么用ORC？（列存+压缩，分析查询IO骤降）

## 常见坑

- 大表order by——亲手制造单reducer灾难
- mapjoin的"小表"判断拍脑袋——默认25MB阈值，超了先压缩/过滤再进

## 延伸

- 同样倾斜问题的Spark版：[Spark性能优化](/vol1-basics/ch01-dsa/18-spark/)
- 取数的上游：[SQL手撕](/vol1-basics/ch01-dsa/16-sql/)
