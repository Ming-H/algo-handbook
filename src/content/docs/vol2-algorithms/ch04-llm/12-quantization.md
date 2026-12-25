---
title: 量化
description: 精度换显存的交易——线性映射与离群值敌人、PTQ/QAT 两门派、GPTQ/AWQ/GGUF 谱系、INT4 的体感与混合精度——LLM 推理部署的主力武器
---

把权重和计算从 FP16 压到 INT8/INT4，显存直降（第 3 章第 17 节的 LLM 特化）：7B 从 14GB 到 4GB 不到，**消费级卡能跑**。代价是一点精度，取决于打包手法。

## 12.1 基本操作与敌人

线性映射：$w \approx s\cdot q$（scale + 零点），**离群值**是主要敌人（个别大权重把一格误差放大，是 LLM 量化的特有难点）。**两门派**：

**PTQ**（训练后量化：校准数据集统计分布定 scale，零训练成本，部署首选）；

**QAT**（量化感知训练：训练时插伪量化算子，精度最好但费训练）。

## 12.2 LLM 的 PTQ 谱系

**GPTQ**：逐层最小化量化误差（Hessian 信息的贪心列量化），老牌、快。**AWQ**：观察到 **~1% 的显著权重**决定精度，按激活分布做 per-channel 缩放保护它们，速度同 GPTQ、某些任务更稳，**当前流行默认**。**GGUF/llama.cpp**：CPU/Mac 本地部署的事实标准。**档位体感**：INT8 几乎无感、INT4 轻损（方法得当可用）、INT3 明显伤。**KV Cache 量化**（第 11 节联动）：激活也压 INT8/FP8，是长上下文的第二个大头。谱系收进一张表：

**表 4-7　LLM 训练后量化方法谱系**

| 方法 | 机制 | 一句话定位 |
|---|---|---|
| LLM.int8() | 离群值保持 FP16、其余 INT8（混合精度分治） | 揭示离群值问题的开山 |
| GPTQ | 逐层 Hessian 信息贪心列量化 | 老牌、快 |
| AWQ | 按激活分布缩放保护约 1% 显著权重 | 当前流行默认 |
| GGUF/llama.cpp | CPU/本地部署的格式与运行时生态 | Mac 本地事实标准 |

## 12.3 数值演算示例

**离群值的账**：一组权重 $[0.1, 0.2, ..., 0.3, 8.0]$（一个离群）做 INT8 均匀量化：scale $\approx 8/127 = 0.063$，小权重的量化误差 $\approx 0.03$（相对 30%！）；AWQ 给离群单独通道缩放，小权重的相对误差回到 1% 级。**显存的换算**：7B 模型 FP16 14GB / INT8 7GB / INT4 3.5GB，**4 倍压缩让 4090（24GB）同时跑模型 + 长 KV**。**精度的体感**：INT4 的 AWQ 在通用基准掉 0.5–1.5 个点、在数学/代码类任务掉更多，**量化损失与任务的数值敏感度相关**（与“4bit”标签无关，是分布决定的）。

## 12.4 小结

量化以线性映射换显存，离群值是敌人、AWQ 的显著权重保护是对症解；PTQ 零成本是部署默认；INT4 可用但按任务验证。与 KV Cache 量化、蒸馏（下一节）组成推理降本三板斧。

> **面试视角**：“量化的基本操作”答线性映射（scale + 零点），敌人是离群值（§12.3 的 30% 相对误差演算）。“GPTQ 与 AWQ 的区别”按表 4-7 答：Hessian 贪心对激活感知缩放，AWQ 保护显著权重的观察（约 1% 决定精度）是核心卖点。数字题“7B 三档显存”（14/7/3.5GB）与“INT4 掉多少分”（通用 0.5–1.5 点、数学代码更多，且取决于分布而非位数标签）。“PTQ 与 QAT 怎么选”答零成本部署对训练换精度。KV Cache 量化作为长上下文的第二大头，常被追问。

## 参考文献

1. Frantar E, Ashkboos S, Hoefler T, et al. GPTQ: accurate post-training quantization for generative pre-trained transformers[C]//International Conference on Learning Representations. 2023.
2. Lin J, Tang J, Tang H, et al. AWQ: activation-aware weight quantization for LLM compression and acceleration[C]//Proceedings of Machine Learning and Systems. 2024.
3. Dettmers T, Lewis M, Belkada Y, et al. LLM.int8(): 8-bit matrix multiplication for transformers at scale（离群值问题）[C]//Advances in Neural Information Processing Systems 35. New Orleans: Curran Associates, 2022: 30318-30332.
