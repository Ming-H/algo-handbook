# 14 spark性能优化（原始笔记）

## Spark概述

Spark是处理大数据常用的计算引擎。是一个用来实现快速而通用的集群计算的平台。扩展了广泛使用的MapReduce计算模型，而且高效地支持更多的计算模式，包括交互式查询和流处理。和MapReduce相比，spark支持内存计算，一般比MapReduce更高效。

## Job

1. spark中的数据都是抽象为RDD的，它支持两种类型的算子操作：Transformation和Action。Transformation算子的代码不会真正被执行。只有当程序里遇到一个action算子的时候，代码才会真正被执行
   - Transformation算子主要包括：map、mapPartitions、flatMap、filter、union、groupByKey、repartition、cache等
   - Action算子主要包括：reduce、collect、show、count、foreach、saveAsTextFile等
2. 当在程序中遇到一个action算子的时候，就会提交一个job，执行前面的一系列操作
   - 如果声明了数据需要cache或者persist，但在action操作前释放掉的话，该数据实际上并没有被缓存
   - 通常一个任务会有多个job，job之间是按照串行的方式执行的；一个job执行完成后才会起下一个job

## Stage

1. 一个job通常包含一个或多个stage，各个stage之间按照顺序执行，job中stage的划分就是根据shuffle依赖进行的
2. 一个job会有多个算子操作，这些算子都是将一个父RDD转换成子RDD。这个过程中会有两种情况
   - 如果一个父RDD的数据只进入到一个子RDD，比如map、union等操作，称之为narrow dependency（窄依赖）
   - 父RDD中的数据进入不同的子RDD，就会形成wide dependency（宽依赖），一般也称为shuffle依赖，比如groupByKey等操作

## Task

1. Task的数量其实就是stage的并行度，RDD在计算的时候每个分区都会起一个task，所以rdd的分区数目决定了总的task数目。每个Task执行的结果就是生成了目标RDD的一个partition
2. 在Map阶段partition数目保持不变，在Reduce阶段，RDD的聚合会触发shuffle操作，聚合后的RDD的partition数目跟具体操作有关，例如repartition操作会聚合成指定分区数。coalesce算子同样可以改变partition的数目，不过只能减少不能增加。repartition和coalesce算子的区别在于前者会引发shuffle，后者则不会

## 开发调优

1. 避免创建重复的RDD
2. 尽可能复用同一个RDD
3. 对多次使用的RDD持久化
4. 尽量避免使用shuffle类算子（shuffle：将分布在集群中多个节点的同一个key拉取到同一个节点上进行聚合或者join等操作）——reduceByKey、join、distinct、repartition
5. 使用map-side预聚合的shuffle操作：每个节点本地对相同的key进行一次聚合操作，这样每个节点本地就只有一条相同的key——reduceByKey
6. 使用高性能的算子
   - 使用reduceByKey/aggregateByKey代替groupByKey
   - 使用mapPartitions代替普通的map（一次处理一个partition的所有数据，存在oom的问题）
   - 使用foreachPartitions代替foreach
   - 使用filter之后进行coalesce操作，手动减少RDD的partition数量
   - 使用repartitionAndSortWithinPartitions代替repartition与sort类操作（在repartition重分区后还要排序，推荐使用）
7. 广播大变量
8. 使用Kryo优化序列性能（Kryo序列化机制比java序列化机制性能高10倍左右）
9. 优化数据结构

## 资源调优

spark作业基本运行原理（原笔记有图）

1. num-executors：用于设置spark作业总共需要多少个executor进行来执行。一般设置50～100个进程比较合适
2. executor-memory：用于设置每个Executor进程的内存。每个Executor进程的内存设置为4g～8g比较合适
3. executor-cores：用于设置每个Executor进程的CPU core数量。设置为2～4比较合适
4. driver-memory：用于设置Driver进程的内存。通常不设置或者设置为1g
5. spark.default.parallelism：用于设置每个stage的默认task数量。设置该参数为num-executors * executor-cores的2~3倍较为合适
6. spark.storage.memoryFraction：用于设置RDD持久化数据在Executor内存中能占的比例，默认是0.6
7. spark.shuffle.memoryFraction：用于设置shuffle过程中一个task拉取到上个stage的task的输出后进行聚合操作时能够使用的Executor内存的比例，默认是0.2

## 数据倾斜调优

1. 数据倾斜发生的原理：在进行shuffle的时候，必须将各个节点上相同的key拉取到某个节点上的一个task来进行处理，比如按照key进行聚合或join等操作。此时如果某个key对应的数据量特别大的话，就会发生数据倾斜
   - 可能会触发shuffle操作的算子：distinct、groupByKey、reduceByKey、aggregateByKey、join、cogroup、repartition
2. 如何定位数据倾斜的代码
   - 某个task执行特别慢
   - 某个task莫名内存溢出
   - 查看导致数据倾斜的key的数据分布情况
3. 数据倾斜的解决方案
   - 使用hive etl预处理数据
   - 过滤少数导致倾斜的key
   - 提高shuffle操作的并行度
   - 两阶段聚合：局部聚合和全局聚合
   - 将reduce join转为map join
   - 采样倾斜key并分拆join操作
   - 使用随机前缀和扩容RDD进行join
   - 多种方案组合使用

## Shuffle调优
（原笔记此节为空）
