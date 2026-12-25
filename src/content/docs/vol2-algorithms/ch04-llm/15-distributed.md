---
title: 分布式训练
description: 模型装不下一张卡之后的阶梯——DDP 与 Adam 的 16 字节账、ZeRO 三级切什么、3D 并行的维度分工（TP 机内/PP 跨机/DP 外层）、FSDP 与心智模型——算力的组织学
---

一张卡装不下大模型，就像一个仓库装不下货：

**开分店**（DP：每卡完整模型各算一批）、

**货架分拆**（TP：一层切给多卡）、**流水作业**（PP：层段排队）；DeepSpeed 的 ZeRO 则问：每张卡真的需要存全套东西吗？（第 3 章第 17 节的规模化续章。）

## 15.1 DDP 与 Adam 的账

**DDP**（数据并行）：每卡完整模型 + 不同数据，反向后 AllReduce 同步梯度。瓶颈是**Adam 的显存账**：混合精度下每参数 16 字节（FP16 权重 2 + FP16 梯度 2 + FP32 主权重 4 + 一阶动量 4 + 二阶动量 4），7B 模型训练态合计 112GB，**DDP 的冗余在于每卡都存全套**。

## 15.2 ZeRO 三级

**ZeRO-1**（切优化器状态）：各卡只存自己那份，显存降最多、通信几乎不增。**ZeRO-2**（+ 切梯度）。**ZeRO-3**（+ 切参数）：参数按需流动聚合，**数百亿单机可训**；代价：通信量约 1.5 倍。附 ZeRO-Offload/Infinity（状态卸 CPU/NVMe）。**FSDP** 是 PyTorch 原生的类 ZeRO-3 实现。

## 15.3 3D 并行

$$
\text{TP} \times \text{PP} \times \text{DP}
$$

**TP**（张量并行）：层内切（attention 头/FFN 列），通信最重，**绑机内**（NVLink）。**PP**（流水线并行）：层间切段排队，通信轻，**可跨机**；1F1B 调度治气泡。**DP**：最外层复制扩吞吐。**经验法则**：TP 机内、PP 跨机、DP 包外面；先 ZeRO 到瓶颈再上 3D。超大规模的当代实践是再加序列维（上下文并行 CP）成 4D：Llama 3 405B 以 1.6 万张 H100 按 TP+PP+CP+DP 组织训练。**心智模型**（够用版）：7B LoRA = 单卡；7B 全参 = 8 卡 DDP/ZeRO-2；70B 全参 = ZeRO-3 + 64 卡级；百亿预训练 = 3D + 千卡。

## 15.4 数值演算示例

**Adam 的现场账**：7B 参数 × 16 字节 = 112GB（状态 + 权重 + 梯度）；单张 A100-80G 装不下 → ZeRO-2 下 8 卡分摊梯度与优化器状态（98GB/8 ≈ 12GB/卡）+ 每卡完整权重 14GB（FP16）≈ 26GB/卡，**富余**。**ZeRO-3 的通信换显存**：前向到某层时从各卡聚合该层参数（AllGather）、用完即弃；通信量 ≈ 每层两次聚合（前向+反向）× 参数量 vs DDP 的一次梯度 AllReduce，**约 1.5 倍通信买 N 倍显存**。**TP 的两卡一步**：$Y = XW$，$W = [W_1, W_2]$（列切），各卡算 $XW_i$ 后 AllGather 拼接，**每层两次通信**（前向拼 + 反向散）；NVLink 带宽是生命线（跨机以太网下 TP 几乎不可用）。

## 15.5 小结

DDP 冗余在每卡全套（16 字节/参数的账要会现场拆）；ZeRO 三级逐步切（状态→梯度→参数）；3D 并行按通信成本分层（TP 机内/PP 跨机/DP 外层）；FSDP 是原生替代。本章十五节至此收束，第 8 章将把这些模型装进系统。

> **面试视角**：显存账是硬通货：“7B 训练态要多少显存”现场拆 16 字节/参数的五行账（FP16 权重+梯度、FP32 主权重、一二阶动量）得 112GB。“ZeRO 三级各切什么”：优化器状态、加梯度、加参数，通信换显存的阶梯（1.5 倍通信买 N 倍显存）。“3D 并行怎么摆”：TP 绑机内（NVLink 生命线）、PP 跨机、DP 包外层，经验法则一句话。心智模型题“7B LoRA/7B 全参/70B 全参各要什么配置”按 §15.3 的阶梯答。FSDP 与 ZeRO-3 的关系（原生对等实现）常作收尾追问。

## 参考文献

1. Rajbhandari S, Rasley J, Ruwase O, et al. ZeRO: memory optimizations toward training trillion parameter models[C]//Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis. Atlanta: IEEE, 2020: 1-16.
2. Shoeybi M, Patwary N, Puri R, et al. Megatron-LM: training multi-billion parameter language models using model parallelism[EB/OL]. (2019-09-17)[2026-12-22]. https://arxiv.org/abs/1909.08053.
3. Zhao Y, Gu A, Varma R, et al. PyTorch FSDP: experiences on scaling fully sharded data parallel[J]. Proceedings of the VLDB Endowment, 2023, 16(12): 3848-3860.
