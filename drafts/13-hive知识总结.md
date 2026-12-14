# 13 hive知识总结（原始笔记）

## 数据倾斜的原因

1. Key分布不均匀
2. 业务数据本身的原因
3. 建表考虑不周
4. 某些sql本身导致数据倾斜

## 如何避免数据倾斜

1. 给key一个随机值，打散key
2. hive中参数调节，作用：有数据倾斜时进行负载均衡
   - hive.map.aggr=true
   - hive.groupby.skewindata=true
3. Sql语句的调节
   - 选用join key分布最均匀的表作为驱动表
   - 大小表关联，让小表先进内存
   - 大表join的时候，把空值的key变成一个字符串加上一个随机数，把倾斜的数据分到不同的reduce上
   - count distinct大量相同的特殊值

## sort by、order by、cluster by、distribute by的区别

1. Sort by：不是全局排序，其在数据进入reduce前完成排序
2. order by：对输入做全局排序，因此只有一个reducer，如果有多个reducer无法保证全局排序；计算规模较大，时间较长
3. cluster by：除了具有distribute by的功能，还具有sort by的功能
4. distribute by：按照指定的字段对数据进行划分，输出到不同的reduce中

## 内部表与外部表的区别

1. 创建内部表的时候，会将数据移动到数据仓库指向的路径；创建外部表的时候，仅记录数据所在的位置
2. 删除外部表的时候，只删除元数据，不删除数据；删除内部表的时候，元数据和数据都会被删除
3. 外部表更加安全和灵活，易于数据的共享

## hive的数据类型

1. 简单数据类型：整型、字符串、时间戳、日期、浮点型
2. 复杂数据类型：映射（map）、结构体（struct）、数组（array）

## hive的文件存储格式及文件的压缩格式

1. TextFile：默认格式，存储方式为行存储，数据不做压缩，磁盘开销大，数据解析开销大
2. SequenceFile：hadoop提供的一种二进制文件
3. RCFile：按行分块，每块按列存储
4. ORCFile：按行分块，每块按列存储，压缩快，快速列存取

## Hive中三种自定义函数

1. UDF：单行进入，单行输出
2. UDAF：多行进入，单行输出
3. UDTF：多行进入，多行输出

## hive的优化

1. fetch抓取：修改配置文件 hive.fetch.task.conversion=more，修改好全局查找和字段查找以及limit都不会触发MR任务
2. 本地模式：当输入的数据较小时，可以用本地模式
3. group by：默认情况下map阶段同一key的数据会发给一个reduce，当一个key数据过大就会倾斜，并不是所有的聚合操作都需要reduce端完成，很多聚合操作都可以先在map端进行部分聚合，最后在reduce端得出最终结果
   - 开启在map端聚合：hive.map.aggr = true
   - 在map端进行聚合操作的条目数：hive.groupby.mapaggr.checkinterval = 100000
   - 有数据倾斜的时候进行负载均衡：hive.groupby.skewindata = true
4. count distinct去重：大的数据集先用count distinct查找重复的字段，然后用group by再去重
5. 行列过滤
   - 列处理：只拿自己需要的列，如果有尽量使用分区过滤
   - 行处理：在分区裁剪的时候，当使用外关联的时候，先完全关联再过滤
6. 动态分区调整
   - 开启动态分区：hive.exec.dynamic.partition=true
   - 设置为非严格模式：hive.exec.dynamic.partition.mode = nostrict
   - 实操：创建分区表、加载数据到分区表中、创建目标分区、设置动态分区、查看目标分区表的分区情况
7. 小文件进行合并：在map执行之前合并小文件，减少map的数量，设置 set hive.input.format = org.apache.hadoop.hive.ql.io.CombineHiveInputFormat
8. 调整map的数量和reduce的数量
9. 并行执行：在Hive中可能有很多个阶段，这些阶段可以并行完成，设置并行：set hive.exec.parallel = true
10. JVM的重用：缺点是task槽会被占用，一直要等到任务完成才会释放
