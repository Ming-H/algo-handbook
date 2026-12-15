---
title: Hive 调优
description: 数据倾斜的扶贫学——原因四连与三板斧（参数/SQL 改写/建表侧）、四种 by 的辨析、内外表与 ORC 列存、优化清单速查——离线数仓的日常维护手册
---

# 17 Hive 调优

搬家公司的货车按房间分车：大部分房间一个箱子，有个房间一万件——**所有车都到了，这辆还在装**。数据倾斜就是 key 分布的"贫富悬殊"；调优 = **扶贫或分户**。

## 17.1 倾斜的原因与三板斧

**原因四连**：key 分布不均（业务固有——大 V 的数据量）；业务逻辑（空值都路由到一个 reducer）；建表没分区；SQL 写法（distinct、大表 join 的空 key）。**三板斧**（代价从低到高）：**参数开关**（`hive.groupby.skewindata=true` 两个 MR job——第一个随机打散做样本、第二个按结果分发）；**SQL 改写**（空 key 加随机前缀打散、大小表 mapjoin（小表先进内存——**没有 shuffle 就没有倾斜**）、count distinct 改先 group by 再 count）；**建表侧**（分区按 dt/城市、分桶按 key 哈希）。

## 17.2 四种 by 与表知识

| 关键字 | 语义 |
|---|---|
| `ORDER BY` | 全局排序——**单 reducer**（大表 = 自造倾斜） |
| `SORT BY` | 每个 reducer 内局部有序 |
| `DISTRIBUTE BY` | 指定字段分发到 reducer |
| `CLUSTER BY` | = DISTRIBUTE BY + SORT BY 同字段 |

**内外表**：内部表删表删数据（托管）、外部表只删元数据——共享数据用外部表。**文件格式**：TextFile → **ORC/Parquet（列存 + 压缩——读列少时 IO 数量级降）**。**UDF 三件套**：UDF 一进一出 / UDAF 多进一出 / UDTF 一进多出。

## 17.3 数值演算与坑

**skewindata 的一步**：group by key 倾斜——第一个 job 按随机前缀分组得各 key 的分布样本；第二个按样本把 key 均衡分发——**两轮 MR 换均衡**。**mapjoin 的一步**：小表 20MB（阈值 25MB 默认）——整表进内存广播，每 mapper 本地 join——**shuffle 消失，倾斜不可能发生**。**坑**：大表 `ORDER BY`（单 reducer 灾难——用 `SORT BY + DISTRIBUTE BY` 局部序）；mapjoin 的小表判断拍脑袋试试先压缩/过滤。

## 17.4 小结

倾斜的发现（某 task 异常慢）与三板斧（参数/SQL/建表）；四种 by 辨析与内外表、ORC；优化清单（fetch 抓取/本地模式/并行执行/小文件合并/动态分区）报菜名级熟悉。下一节：Spark 性能优化。

## 习题

1. 构造倾斜数据集并触发倾斜（空 key 集中的 join）——三板斧逐级应用并记录各步的 task 耗时分布。
2. 四种 by 的输出对照实验（单 reducer vs 多 reducer 的排序结果）；CLUSTER BY 的等价拆解。
3. ORC vs TextFile 的读列性能对比（只读 3 列 vs 全列）——列存收益的量化。
4. 动态分区的实操（nostrict 模式）与分区爆炸（每天数千分区）的防护。
5. 小文件合并的触发条件与 CombineHiveInputFormat 的效果——count(*) 的 MR 消失验证。
6. 实践题：为日常任务的调优档案——倾斜诊断方法、三板斧的适用记录、优化前后的运行时长账本。

## 参考文献

1. 《Hive 编程指南》.
2. drafts/13（本地底稿）.
