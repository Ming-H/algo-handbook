---
title: SQL 手撕
description: 算法岗笔试的 SQL 固定三件套——窗口函数（三排名的区别/分组内排名/累计与滑动）、连续登录的日期减行号法、留存率的自连接、Hive 方言与行转列——取数自由的入场券
---

# 16 SQL 手撕

SQL 与算法同权重（很多公司各一道）。考三样：**窗口函数**（排名/累计）、**自连接/日期处理**、**行转列**——知道窗口函数存在，很多题一行搞定；不知道，join 到天荒地老。

## 16.1 窗口函数

```sql
-- 三排名的区别（必考）
RANK()       OVER(ORDER BY gmv DESC)  -- 1,1,3     并列跳号
DENSE_RANK() OVER(ORDER BY gmv DESC)  -- 1,1,2     并列不跳
ROW_NUMBER() OVER(ORDER BY gmv DESC)  -- 1,2,3     不并列

-- 各组 TopN（万能解）
SELECT * FROM (
  SELECT *, ROW_NUMBER() OVER(PARTITION BY user_type ORDER BY gmv DESC) AS rn
  FROM t
) sub WHERE rn <= 3;

-- 累计与近 7 日滑动
SUM(gmv) OVER(PARTITION BY uid ORDER BY dt)                          -- 累计
SUM(gmv) OVER(PARTITION BY uid ORDER BY dt
              ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)              -- 近 7 日
LAG(dt) OVER(PARTITION BY uid ORDER BY dt)                          -- 环比原料
```

## 16.2 三件套

**连续登录 N 天**：`DATE_SUB(dt, ROW_NUMBER() OVER(PARTITION BY uid ORDER BY dt))` 分组——**连续日期减行号后同组**。**次日留存**：自连接或 DATEDIFF（`login(dt+1)` 的存在性判断）。**行转列**：`SUM(CASE WHEN subject='数学' THEN score END AS math)`（宽表）；`UNION ALL`（长表）。

## 16.3 数值演算与坑

**连续登录的一次手算**：登录日 $(1, 2, 3, 5, 6)$、行号 $(1..5)$——日期减行号得 $(0, 0, 0, 1, 1)$——**前三天一组（连续 3 天）、后两天一组**——分组后再 `COUNT(*) >= N`。**窗口函数在 WHERE 里**：语法错误——**WHERE 时窗口还没算**（套子查询）。**Hive 方言**：`collect_list`/`explode + LATERAL VIEW`；GROUP BY 后 SELECT 只能带分组键与聚合（窗口不受此限）。

## 16.4 小结

窗口函数一通百通（排名/累计/滑动/LAG）；日期减行号是连续问题的王牌；行转列条件聚合。刷题量：LeetCode 数据库 50 道 + 牛客大厂真题 ≈ 两周每天一小时。下一节：Hive 调优。

## 习题

1. 手算日期减行号的分组法在含周末断档的登录表（1,2,4,5）——验证断档正确分组。
2. 次日留存与 7 日留存的两种写法（自连接 vs DATEDIFF + 条件聚合）——大表下的性能对比。
3. 累计与滑动的手算（含 ROWS 与 RANGE 的区别）；月内重置的 PARTITION 设计。
4. 行转列的双向实现（宽→长 UNION ALL / 长→宽 CASE）；动态列的兜底方案。
5. 窗口 + CASE 的组合题：每组前 N 且满足条件的双重过滤。
6. 实践题：LeetCode 数据库 50 题限时训练 + 牛客 Hive 真题 10 道——总结方言差异表。

## 参考文献

1. LeetCode 数据库题库. / 牛客 SQL 大厂真题.
2. 代码随想录 SQL 系列.
