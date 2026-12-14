---
title: SQL手撕
description: 窗口函数、行转列、连续登录——笔试SQL的固定三件套
---

# SQL手撕

> 一句话：算法岗笔试的SQL固定考三样——**窗口函数（排名/累计）、自连接/日期处理、行转列**；算法工程师的日常是"取数自由"，SQL是入场券。

## 直觉解释

SQL手撕和算法手撕同权重（很多公司各一道）。区别在于SQL考的是**表达力**：知道窗口函数存在，很多题一行搞定；不知道，join到天荒地老。

## 核心内容

**窗口函数（SQL手撕的核心武器，一通百通）**：

```sql
-- 排名三兄弟的区别（必考）
RANK()       OVER(ORDER BY gmv DESC)  -- 1,1,3     并列跳号
DENSE_RANK() OVER(ORDER BY gmv DESC)  -- 1,1,2     并列不跳
ROW_NUMBER() OVER(ORDER BY gmv DESC)  -- 1,2,3     不并列

-- 分组内排名（TopN per group的万能解）
ROW_NUMBER() OVER(PARTITION BY user_type ORDER BY gmv DESC)

-- 累计/滑动（累计和、环比的原料）
SUM(gmv) OVER(PARTITION BY uid ORDER BY dt)             -- 累计
SUM(gmv) OVER(PARTITION BY uid ORDER BY dt
              ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) -- 近7日滑动

-- 取上一行（环比/连续判定的原料）
LAG(dt)  OVER(PARTITION BY uid ORDER BY dt)             -- 上一行日期
```

**经典题型三件套**：

1. **各组TopN**（每个部门工资前三）：窗口排名+子查询过滤`rn <= 3`——窗口函数第一应用
2. **连续登录N天**：`date - ROW_NUMBER()`分组法——**连续日期减去行号后在同组**（窗口函数解连续问题的王牌套路）
3. **留存率**（次日留存/7日留存）：自连接或`DATEDIFF`——`login(dt+1)`的存在性判断

**行转列/列转行**：

```sql
-- 行转列（宽表）：条件聚合
SUM(CASE WHEN subject='数学' THEN score END) AS math   -- MAX也常用
-- 列转行（长表）：UNION ALL
```

**日期处理速记**：`DATEDIFF(d1,d2)`（差天数）、`DATE_ADD(dt, INTERVAL 1 DAY)`、`DATE_FORMAT(dt,'%Y%m%d')`——**hive和mysql的函数名有方言差，笔试写清一种声明即可**。

**Hive SQL的特殊性**（大厂笔试常是Hive方言）：

- `collect_list/collect_set`（聚合收集）、`explode`+LATERAL VIEW（炸开）
- `ROW_NUMBER`等窗口完全一致；但**不等值join慢**（转化成等值或窗口）
- `GROUP BY`后SELECT只能带分组键和聚合——窗口函数不在此列（这就是它存在的意义）

**刷题策略**：LeetCode数据库题50道（简单+中等全刷）覆盖90%笔试；**牛客SQL大厂真题**熟悉Hive方言——共两周每天1小时的量。

## 面试怎么问

- 手撕：每组TopN（窗口函数+子查询两分钟）/ 连续登录三天（说"日期减行号分组"直接过）/ 次日留存（自连接）
- 追问：三个排名函数的区别？窗口和GROUP BY的本质区别？（分组不折叠——保留明细行）
- 概念：窗口函数的执行顺序在哪一步？（在GROUP BY/HAVING之后、ORDER BY之前）

## 常见坑

- 窗口函数写在WHERE里——语法错误（**WHERE时窗口还没算**，套子查询）
- 连续登录题想用自连接——能做但数据量爆炸，日期减行号是O(n)正解

## 延伸

- 窗口函数的大规模执行（Hive/Spark）：[Hive调优](/vol1-basics/ch01-dsa/17-hive/)
- 取数是特征工程的上游：[第6章·广告特征工程](/vol3-applications/ch06-ads-rec/20-features/)
