---
title: DFS与BFS
description: 遍历的两大门派——回溯=DFS+撤销，网格题和状态图题的总框架
---

# DFS与BFS

> 一句话：DFS一条路走到黑再回头（配撤销=回溯），BFS一层层扩散（配队列=最短路）——**网格题和状态空间题的总框架**。

## 直觉解释

走迷宫：DFS是"不见南墙不回头"的深度探险家（适合"找出所有/存不存在"）；BFS是"水波纹扩散"（适合"最短几步"——**第一次到达就是最短**，无权图的天然性质）。

## 核心内容

**回溯万能模板（背）**：

```python
def backtrack(路径, 选择列表):
    if 满足结束条件:
        res.append(路径[:])        # 注意拷贝！
        return
    for 选择 in 选择列表:
        if 不合法: continue          # 剪枝
        做选择（路径.append）
        backtrack(...)
        撤销选择（路径.pop）          # 回溯的灵魂
```

**回溯三大高频家族**：

- **组合**（77组合/39组合总和/40有重复需排序去重）：`for i in range(start, n)`——**start防重复选**
- **排列**（46全排列/47去重）：用used数组，每层从头选
- **棋盘**（51N皇后/37解数独）：行做深度、列+斜做约束

**去重的口诀**：**"同一层去重，同一枝不去"**——排序后`if i > start and nums[i]==nums[i-1]: continue`（组合）/`used[i-1]==False`版（排列）。

**网格DFS/BFS（岛屿家族）**：

```python
def dfs(grid, i, j):
    if 越界 or grid[i][j] != '1': return
    grid[i][j] = '0'                # 标记代替visited（原地去重）
    for di, dj in [(1,0),(-1,0),(0,1),(0,-1)]:
        dfs(grid, i+di, j+dj)
```

- 岛屿数量（200）：每个'1'起爆一次DFS，计数
- 腐烂橘子（994）：**多源BFS**——所有腐烂点同时入队，"分钟数"=BFS层数
- 被围绕的区域（130）：**反向思维**——从边界O做DFS，没被染色的才是被围的

**BFS最短步模板**（无权图通用）：

```python
queue, visited, step = deque([(start, 0)]), {start}, 0
while queue:
    cur, d = queue.popleft()
    if cur == target: return d
    for nxt in neighbors(cur):
        if nxt not in visited:
            visited.add(nxt); queue.append((nxt, d+1))
```

- **状态BFS**（滑动谜题773/开锁752）：节点不是格子是**状态**（字符串编码）， visited存状态——"把什么当节点"是这类题的第一步
- **双向BFS**（开锁升级版）：两头一起扩散，小的那头先动——搜索空间从b^d降到2×b^(d/2)

**DFS vs BFS选型**：要所有解→回溯（DFS）；要最短/最少步→BFS；空间：DFS=深度×分支的栈、BFS=宽度爆炸（**BFS内存是隐藏考点**）。

## 面试怎么问

- 手撕：全排列（+去重版）/ N皇后（约束的写法）/ 岛屿数量（问"不修改原数组怎么做"→visited）/ 腐烂橘子（多源BFS的概念）
- 追问：为什么`路径[:]`要拷贝？（append的是引用，回溯后会变空）/ 同层去重和同枝去重的区别？
- 概念：BFS为什么给最短路？（队列的单调分层性质——无权图专属福利）

## 常见坑

- 忘拷贝路径——结果是全空的经典bug
- BFS不用visited——同层节点互访，队列指数爆炸

## 延伸

- 递归心法的源头：[二叉树](/vol1-basics/ch01-dsa/06-tree/)
- 图论的完整版：[图](/vol1-basics/ch01-dsa/07-graph/)
