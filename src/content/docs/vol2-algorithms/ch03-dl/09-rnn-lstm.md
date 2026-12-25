---
title: RNN 与 LSTM/GRU
description: 序列方向的连乘病理与门控解法——BPTT 的梯度展开、LSTM 三门一带的完整方程组、加法传送带治消失的机制、sigmoid/tanh 的功能分工、GRU 的精简、以及 RNN 的两大死穴
---

前馈网络的输入是定长向量；语言、行为序列、传感信号是**变长且有序**的。

循环神经网络（RNN）以“隐状态滚动背包”处理它：每步读一个元素、更新一次记忆。

本节的主线仍是第 3 节的连乘病理——只是连乘的方向从**深度**换成了**时间**（§9.1），LSTM 的门控是对症之药（§9.2–§9.3），GRU 做减法（§9.4），RNN 的两大死穴收尾（§9.5）。

## 9.1 RNN 与时间方向的 BPTT

$$
\boldsymbol{h}_t = \tanh\big(W_h \boldsymbol{h}_{t-1} + W_x \boldsymbol{x}_t\big),
\tag{9.1}
$$

参数 $(W_h, W_x)$ **跨时间步共享**，模型以同一套“读入-记忆”规则处理任意长度。

训练按时间展开后做反向传播（BPTT，backpropagation through time）：首步梯度回传到 $\boldsymbol{h}_0$ 要经过 $T$ 次 $W_h^{\mathsf{T}}\mathrm{diag}(\tanh')$ 的连乘，**与深度网络的连乘同构，但步数即序列长度**（长序列=超深网络）。

梯度的粗糙界是 $\|W_h\|^T$：谱半径小于一指数衰减（长依赖学不到）、大于一急剧增长。

因此**训 RNN 必配梯度裁剪**（急剧增长的保险丝，第 3 节手术四）；消失侧无丝可裁，等结构药。

![图 3-9 序列建模的两条梯度通道与 LSTM 的传送带](./assets/rnn-lstm.svg)

## 9.2 LSTM：三门一带的完整方程

长短期记忆网络（LSTM）为“长依赖”而生，其细胞是三条 sigmoid 门控流与一条加法传送带的组合（图 3-9(b)）：

$$
\begin{aligned}
\boldsymbol{f}_t &= \sigma\big(W_f[\boldsymbol{h}_{t-1};\boldsymbol{x}_t] + \boldsymbol{b}_f\big) && \text{遗忘门：旧记忆留多少}\\
\boldsymbol{i}_t &= \sigma\big(W_i[\boldsymbol{h}_{t-1};\boldsymbol{x}_t] + \boldsymbol{b}_i\big) && \text{输入门：新信息写多少}\\
\tilde{\boldsymbol{c}}_t &= \tanh\big(W_c[\boldsymbol{h}_{t-1};\boldsymbol{x}_t] + \boldsymbol{b}_c\big) && \text{候选记忆}\\
\boldsymbol{c}_t &= \boldsymbol{f}_t \odot \boldsymbol{c}_{t-1} + \boldsymbol{i}_t \odot \tilde{\boldsymbol{c}}_t && \text{传送带：加法更新}\\
\boldsymbol{o}_t &= \sigma\big(W_o[\boldsymbol{h}_{t-1};\boldsymbol{x}_t] + \boldsymbol{b}_o\big) && \text{输出门：暴露多少}\\
\boldsymbol{h}_t &= \boldsymbol{o}_t \odot \tanh(\boldsymbol{c}_t)
\end{aligned}
\tag{9.2}
$$

**治消失的机制**在第四行：$\boldsymbol{c}_t$ 对 $\boldsymbol{c}_{t-1}$ 的导数是 $\boldsymbol{f}_t$（逐元素、可学到接近 1），**乘性衰减变成了门控可控的乘法 + 无衰减的加法**，梯度经传送带直通几十步（图 3-9(a) 绿通道）。原论文把这条通路命名为**恒定误差传送带**（constant error carousel，CEC）。它比 ResNet 的恒等映射早十八年出现，同一思想先在时间轴上被发明（1997）、又在深度轴上被重新发明（2015），是“加法直通治连乘”这条原理的两次独立落地。**门为何必须饱和**（第 2 节的论断在此兑现）：门的语义是开关比例，sigmoid 输出 $(0,1)$ 且能饱和关死/全开，ReLU 做门关不死；候选记忆用 tanh 则要零中心、量级受控的增量。

## 9.3 双向与深层

**双向 RNN**（BiLSTM）：正反各跑一遍、输出拼接，编码任务（NER、句子表示）看到全句再标注每个位置；**生成/流式任务禁用**（看不到未来）。深层堆叠（stacked LSTM）与残差组合是标配；实际收益的规律：序列短（<50 步）时双层足矣，长序列的收益主要来自门控与 dropout 的配合而非堆层数。

## 9.4 GRU：减法版

门控循环单元（GRU）把三门压成两门、传送带与隐状态合一：

$$
\boldsymbol{z}_t = \sigma(W_z[\boldsymbol{h}_{t-1};\boldsymbol{x}_t]),\quad \boldsymbol{r}_t = \sigma(W_r[\cdot]),\quad \tilde{\boldsymbol{h}}_t = \tanh\big(W[\boldsymbol{r}_t\odot\boldsymbol{h}_{t-1};\boldsymbol{x}_t]\big),\quad \boldsymbol{h}_t = (1-\boldsymbol{z}_t)\odot\boldsymbol{h}_{t-1} + \boldsymbol{z}_t\odot\tilde{\boldsymbol{h}}_t.
\tag{9.3}
$$

更新门 $\boldsymbol{z}_t$ 同时扮演遗忘与输入（两份配额自动互补为 1）、重置门 $\boldsymbol{r}_t$ 决定写候选时看多少旧状态。参数省约 1/4、效果常与 LSTM 打平（无定论，跑实验定）；工程口径：**默认 LSTM（数据大、要稳），要快要小用 GRU**。两者的结构差异收进一张表：

**表 3-8　LSTM 与 GRU 结构对照**

| 维度 | LSTM | GRU |
|---|---|---|
| 门数 | 三门（遗忘/输入/输出） | 两门（更新/重置） |
| 状态 | 细胞态 $\boldsymbol{c}_t$ 与隐态 $\boldsymbol{h}_t$ 分离 | 合一（$\boldsymbol{h}_t$ 即记忆） |
| 写入配额 | 遗忘与输入独立（可不写不清） | 更新门强制互补（$z$ 与 $1{-}z$） |
| 参数量 | $4n(n{+}x)$（四组投影，$n$ 隐宽 $x$ 输入宽） | $3n(n{+}x)$（省约四分之一） |
| 输出控制 | 输出门显式控制暴露 | 无（状态直接可见） |

## 9.5 两大死穴与数值演算

**死穴一（无法并行）**：$\boldsymbol{h}_t$ 依赖 $\boldsymbol{h}_{t-1}$，序列只能逐步串行，长序列训练极慢（GPU 的并行算力被浪费）。**死穴二（变长与统计不齐）**：batch 内长度不齐使 BN 无法定义（第 6 节 LN 的动机）。两者共同把 NLP 的接力棒交给注意力（第 11–12 节）；但 RNN 未死：流式/在线场景（实时转写）与兴趣序列建模（第三卷 DIN 家族）仍按它的优势部署。

**数值演算（传送带的手感）**。设某记忆维 $c=1.0$，$f_t\equiv0.99$（几乎全留）：100 步后 $0.99^{100}\approx0.366$，百步记忆保留三分之一（RNN 同条件下 $\tanh'$ 连乘早已归零）；$f_t\equiv1$：永不衰减（恒等直通）。对照门全开写入 $i_t=1, \tilde c=2$：$c$ 从 1 变 2，一步覆盖。**门控的记忆经济学**：留多少、写多少、露多少，三旋钮逐维独立可学。**门饱和演算**：$\sigma(4)\approx0.982$（关不死程度约 2%），sigmoid 在 $|z|>4$ 即近似开关。

## 9.6 小结

RNN 把深度连乘搬到时间轴，LSTM 以“门控乘法+加法传送带”取得长程梯度的通行证，GRU 做参数减法，双向借“未来信息”换编码质量。它在并行性上的死穴催生了注意力机制：下一节将看到，注意力正是把“逐位串行的记忆读写”改写成“一次矩阵乘法的全序检索”。

> **面试视角**：LSTM 是序列模型的高频考点。手写式 (9.2) 的六行方程是基本盘，随后必问“为什么它能治梯度消失”：答加法传送带（CEC）对连乘的改写，能说出恒定误差传送带这个原名是加分项。“LSTM 与 GRU 怎么选”按表 3-8 答，重点讲互补约束（GRU 的 $z$ 与 $1{-}z$）与独立配额（LSTM 可不写不清）的语义差异。“为什么 RNN 被 Transformer 取代”答两大死穴（串行无法并行、变长统计不齐），再补一句“流式场景 RNN 仍有优势”展示边界感。数值题即 §9.5 的传送带演算：$0.99^{100}\approx0.37$ 对 $\tanh'$ 连乘归零的对照。

## 参考文献

1. Hochreiter S, Schmidhuber J. Long short-term memory[J]. Neural Computation, 1997, 9(8): 1735-1780.
2. Gers F A, Schmidhuber J, Cummins F. Learning to forget: continual prediction with LSTM（遗忘门的补全：原版 LSTM 无遗忘门）[J]. Neural Computation, 2000, 12(10): 2451-2471.
3. Cho K, van Merrienboer B, Gulcehre C, et al. Learning phrase representations using RNN encoder-decoder for statistical machine translation（GRU）[C]//Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing. Doha: ACL, 2014: 1724-1734.
4. Pascanu R, Mikolov T, Bengio Y. On the difficulty of training recurrent neural networks[C]//Proceedings of the 30th International Conference on Machine Learning. Atlanta: PMLR, 2013: 1310-1318.
5. Olah C. Understanding LSTM networks（细胞图的经典可视化）[EB/OL]. (2015-08-27)[2026-12-22]. https://colah.github.io/posts/2015-08-Understanding-LSTMs/.
