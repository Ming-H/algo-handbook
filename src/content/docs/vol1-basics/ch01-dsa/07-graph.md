---
title: 图
description: 节点 + 边的世界——存储两法、BFS+visited 的骨架、拓扑排序（Kahn）、并查集的路径压缩与按秩合并、最短路四档选型、Trie 前缀树——离散结构的总纲
---

城市地图：地点是节点、路是边。问“能不能到”（连通性 → BFS/并查集）、“怎么走最短”（最短路）、“先修哪门课”（依赖 → 拓扑排序）：图题千变，内核就这五件套。

## 7.1 存储与遍历

**邻接表**（`defaultdict(list)`，省空间、遍历邻居 $O$（度），**默认**）vs 邻接矩阵（$n^2$、查边 $O(1)$，稠密图用）。**遍历 = 树的遍历 + visited**（图有环，没有 visited 会绕死）：

核心模板如下：

```python
def bfs(start):
    queue, visited = deque([start]), {start}
    while queue:
        node = queue.popleft()
        for nxt in g[node]:
            if nxt not in visited:
                visited.add(nxt); queue.append(nxt)
```

## 7.2 拓扑排序（Kahn）

“依赖/A 先于 B/课程表”的信号词。**算法**：入度表 + 队列入零入度节点 → 弹一个、邻居入度 −1、减到零入队。**弹出全部 = 无环**（可完成）；弹不完 = 有环。

## 7.3 并查集

“分组/是否连通/岛屿数量/冗余连接”的瑞士军刀：

```python
parent = list(range(n))
def find(x):                    # 路径压缩
    if parent[x] != x: parent[x] = find(parent[x])
    return parent[x]
def union(a, b): parent[find(a)] = find(b)
```

路径压缩 + 按秩合并 → **近似 $O(1)$ 均摊**。**Trie（前缀树）**：`children dict + is_end` 两字段：“前缀匹配/自动补全/单词搜索”（208/211/212）。

## 7.4 最短路四档

**表 1-1　本节对照表**

| 算法 | 适用 | 复杂度 |
|---|---|---|
| BFS | 无权图 | $O(n+m)$ |
| **Dijkstra** | 非负权 | 堆优化 $O(m\log n)$ |
| Bellman-Ford | 可负权 | $O(nm)$，测负环 |
| Floyd | 多源、n 小 | $O(n^3)$ |

**Dijkstra** = BFS + 堆（“当前最短未定点”的贪心：非负权保证正确性）。**网格最短路**（迷宫、单词接龙 127）= 无权 BFS：**把字符串/格子抽象成节点**是第一步。

## 7.5 数值演算与坑

**Kahn 的一次手算**：课程 0→1、0→2、1→3、2→3：入度 $(0,1,1,2,)$；队列 $[0]$ → 弹 0（1、2 入度归零入队）→ 弹 1（3 入度 1）→ 弹 2（3 入度 0 入队）→ 弹 3：**序 $[0,1,2,3]$，无环**。**并查集的一次合并**：`union(1, 3)`（1 的根 1、3 的根 3）→ `parent[1] = 3`；`find(1)` 触发路径压缩：**下次 find(1) 直达 3**。**坑**：忘 visited（环上死循环）；Dijkstra 忘“弹出判重”（堆里有陈旧条目）。

## 7.6 小结

邻接表 + visited 遍历是骨架；拓扑解依赖、并查集解连通、四档最短路按边权选型；Trie 管前缀。下一节：二分查找：不止有序。

## 参考文献

1. Cormen T H, Leiserson C E, Rivest R L, et al. Introduction to Algorithms[M]. 4th ed. Cambridge: MIT Press, 2022.
2. 代码随想录图论系列[EB/OL]. [2026-12-22]. https://programmercarl.com.
