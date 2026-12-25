---
title: 显存与速度优化
description: 训练侧四板斧（混合精度/梯度累积/激活检查点/优化器状态减负）与推理侧三件套（量化/蒸馏/剪枝）——每项的机制、代价账与诊断先行的纪律
---

模型训得动（第 16 节）之后的问题是训得起、跑得快。优化的总原则先行，即**诊断先于优化**：`nvidia-smi` 看 GPU 利用率，利用率低是**数据管道**问题（喂不饱 GPU），换大卡是冤枉钱；OOM 才动显存三板斧；线上 p99 高先 profile 算子再谈压缩。本节按训练侧（§17.1）与推理侧（§17.2）给工具账本。

## 17.1 训练侧四板斧

**混合精度**（FP16/BF16 计算 + FP32 主权重）：显存近半省、Tensor Core 加速数倍。FP16 的动态范围小，梯度下溢风险用 **loss scaling** 治（损失乘大系数放大梯度、更新前除回）；**BF16** 动态范围与 FP32 同宽（指数位多、尾数位少），免 scaling 更稳，现代卡（Ampere 后）默认。**梯度累积**（第 13 节）：显存不变拿大等效批，治显存不治噪声。**激活检查点**（gradient checkpointing）：前向不存中间激活、反向到该层时**重算**，以时间换空间，显存大降速度约慢三成，长序列/大模型的标配。

**优化器状态减负**：Adam 的动量占大头（FP32 的一二阶各一份 = 每参数额外 8 字节）；8-bit 优化器（bitsandbytes）把动量压成 1 字节，参数量不变、状态瘦身 4 倍。

**吞吐侧**：数据加载流水线（prefetch/num_workers：GPU 饿着的头号原因）、`torch.compile` 类图编译、cudnn.benchmark。注意力时代的专属武器是 FlashAttention（Dao et al., 2022）：以分块（tiling）重排计算次序、削减显存读写，标准注意力的 HBM 访问从 $\Theta(Nd + N^2)$ 降到 $\Theta(N^2d^2/M)$（$M$ 为 SRAM 容量），精确不打折、长序列训练提速二到三倍，是第 4 卷长上下文的基础设施。

## 17.2 推理侧三件套

**表 3-14　推理侧三件套：思路与代价**

| 手段 | 思路 | 代价 |
|---|---|---|
| **量化** | FP16/INT8/INT4 存权重与计算 | INT8 近乎无感；INT4 轻损（方法得当） |
| **蒸馏** | 大模型教小模型（软标签携带类间结构） | 需训练流程与数据 |
| **剪枝** | 砍权重/通道/整层 | 结构性剪枝需重训 |

三件**正交可叠**：蒸馏出小模型、再量化部署是标准流水线。蒸馏的机制值得一句展开：软标签 $q_i$（teacher 输出的概率分布）携带**类间结构**（“猫狗相似甚于猫与卡车”），这是独热标签没有的信息；配合温度 $T$ 放大分布的尾部（$T{=}3{\sim}4$ 常用），student 学到的是几何结构而非仅仅决策边界，Hinton 等（2015）称之为“暗知识”（dark knowledge）。规模化的范例是 DistilBERT（Sanh et al., 2019）：在预训练阶段即做蒸馏，参数量缩四成、保留约 97% 的语言理解能力、推理快六成，证明了“暗知识”可以在预训练期整体搬迁。部署工具链的分工一句话：**ONNX Runtime 是跨平台运行时（模型格式中立项），TensorRT 是 NVIDIA 专用的深度优化（算子融合/精度校准的工业标准）**，两者常串联使用（导出 ONNX 再转 TensorRT 引擎）。选型按精度预算与部署算力定；量化细节（GPTQ/AWQ 等大模型专用武器）在第 4 卷展开，本节立的是“精度换资源”的交易框架。

## 17.3 数值演算示例

**混合精度的显存账**（7B 参数模型）：纯 FP32 训练 $4\times7\mathrm{B}=28$GB 权重 + Adam 状态 $56$GB + 梯度 28GB ≈ 112GB；混合精度：FP16 权重 14GB + FP32 主权重 28GB + FP16 梯度 14GB + FP32 动量 56GB ≈ 112GB，与纯 FP32 打平（权重与梯度各省一半，Adam 状态才是大头）；省这一头的做法是把优化器状态也降精度：省去常驻的 FP16 权重副本、动量与方差放 FP16（28+14+28），总账约 70GB。**这张账单的每一行都值得手算一遍**，它是“为什么微调 7B 要 A100”这类工程报价的底稿。**loss scaling 的一步**：最大梯度 $10^{-8}$（FP16 最小正规数 $\approx6\times10^{-5}$，直接存会下溢为零）；scale $=2^{16}$ 放大到 $6.6\times10^{-4}$ 安全存储、更新前除回。**激活检查点的账**：$L$ 层、每层激活 $a$ 字节，标准存 $La$，检查点只存 $\sqrt{L}$ 个锚点层、其余重算：显存从 $La$ 降到 $2\sqrt{L}\,a$（$L{=}100$ 时省 5 倍）；算力多约一次前向（$\approx$30% 慢）。**INT8 的信噪**：权重分布近 $N(0,\sigma)$、256 级量化，典型相对误差 $\sigma/256\cdot\sqrt{12}\approx1.4\%\sigma$，**精度损失与分布有关，与“8bit”这个标签无关**。

## 17.4 小结

训练侧的账本围绕“显存三巨头”（权重/梯度/优化器状态）与激活展开：混合精度与 8-bit 优化器砍前两者、检查点砍激活、累积绕开 batch 限制。

推理侧以“量化-蒸馏-剪枝”三件正交武器组成精度-资源交易市场。

诊断纪律贯穿：利用率先行、OOM 才动显存、profile 才动压缩。

本卷（第 3 章）至此收束——**第 4 卷把这些零件放大到千亿参数的世界，第 3 卷（应用卷）则把它们装进业务的流水线**。

> **面试视角**：显存账是本节的硬通货：“7B 模型训练要多少显存”（权重+梯度+Adam 状态的三笔账，混合精度下约 70–112GB 的推导，§17.3 手算）在面试白板上出现频率极高。“loss scaling 在治什么”（FP16 下溢，放大梯度再除回）与“BF16 为什么免 scaling”（指数位与 FP32 同宽）是混合精度的标准对问。“激活检查点为什么省”（存 $\sqrt{L}$ 个锚点、其余重算，时间换空间）考复杂度直觉。推理侧则从表 3-14 出题：“蒸馏的软标签好在哪”（类间结构/暗知识）、“量化的精度损失取决于什么”（权重分布而非位数标签）。诊断题“GPU 利用率低先查什么”（数据管道）是送分与送命的分界。

## 参考文献

1. Micikevicius P, Narang S, Alben J, et al. Mixed precision training[C]//International Conference on Learning Representations. 2018.
2. Chen T, Xu B, Zhang C, et al. Training deep nets with sublinear memory cost（梯度检查点）[C]//International Conference on Learning Representations. 2016.
3. Dettmers T, Lewis M, Shleifer S, et al. 8-bit optimizers via block-wise quantization（bitsandbytes）[C]//International Conference on Learning Representations. 2022.
4. Dettmers T, Pagnoni A, Holtzman A, et al. QLoRA: efficient finetuning of quantized LLMs[C]//Advances in Neural Information Processing Systems 36. New Orleans: Curran Associates, 2023.
5. Hinton G, Vinyals O, Dean J. Distilling the knowledge in a neural network（知识蒸馏与暗知识）[EB/OL]. (2015-03-09)[2026-12-25]. https://arxiv.org/abs/1503.02531.
6. Sanh V, Debut L, Chaumond J, et al. DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter[EB/OL]. (2019-10-02)[2026-12-25]. https://arxiv.org/abs/1910.01108.
7. Dao T, Fu D, Ermon S, et al. FlashAttention: fast and memory-efficient exact attention with IO-awareness[C]//Advances in Neural Information Processing Systems 35. New Orleans: Curran Associates, 2022: 16344-16356.
8. Jacob B, Kligys S, Chen B, et al. Quantization and training of neural networks for efficient integer-arithmetic-only inference[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. Salt Lake City: IEEE, 2018: 2704-2713.
