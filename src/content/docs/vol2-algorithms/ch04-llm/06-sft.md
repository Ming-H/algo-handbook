---
title: SFT 与指令微调
description: 从续写机器到听话助手——损失只算回答段的机制、指令数据三来源与质量定律（LIMA）、灾难性遗忘的三味药、Chat 模板的隐性坑、SFT 与 Prompt 的分界——对齐篇首节
---

预训练模型是“读遍全网的书呆子”：若问“写首诗”，它会续写“写首诗的人有哪些”。**SFT（Supervised Fine-Tuning）是岗前培训**——几万条“指令-回答”对教它回答的**姿态**（听指令、有结构、该拒就拒）；教不了多少新知识（知识在预训练）。

## 6.1 机制与数据

**损失只在回答段**：指令部分 mask 掉、只训 response 的 CE loss。**数据三来源**：人工标注、强模型蒸馏（让 GPT-4 写：主流）、开源集清洗。**质量 > 数量**（LIMA 用 1k 精标调出好模型），SFT 教行为不教知识，行为的多样性几千条就够覆盖。InstructGPT 的关键判例值得记住：1.3B 参数经指令微调与偏好对齐后，人类偏好评测胜过未对齐的 175B GPT-3，**对齐的收益可以顶两个数量级的参数**，这是“数据质量路线”对“参数规模路线”的第一次正面胜利。

## 6.2 三个工程问题

**灾难性遗忘**：SFT 后通用能力掉线：三味药：通用数据回放（replay）、LoRA 冻结原权重（下一节）、小学习率 + 1–3 轮（**多了过拟合指令风格**）。**过拟合风格**：回答变模板腔：看验证集的多样性与通用能力指标，不只看指令任务的准确率。**数据配比**：多任务混合（对话/代码/推理/安全拒答）比堆单一任务重要。**Chat 模板的隐性坑**：SFT 的对话格式（role 标记/特殊 token）训推必须完全一致：**模板不匹配是微调模型部署后“变傻”的头号原因**。

## 6.3 与 Prompt 的分界

SFT 固化**稳定、高频、有标准答案**的行为（格式/风格/领域术语）；行为多变、依赖外部知识的用 Prompt/RAG：**“该微调还是该 Prompt”的判断在第 8 卷落地篇反复引用**。

## 6.4 数值演算示例

**损失掩码的一步**：序列 [指令 20 token | 回答 30 token]，只对后 30 个位置计 loss（前 20 个的 logit 不进梯度），**等价于“只考回答”**；全序列计 loss 的对照：模型分心学“复述指令”（指令本来就会，浪费容量）。**遗忘的账**：SFT 三轮后在通用基准（MMLU）掉 3–5 点；加 20% 通用回放后掉幅 <1 点：**回放按比例买回通用性**。**轮数的读法**：指令任务的准确率随轮数单调升、通用性单调降：**最优轮数在两条线的交点附近**。

## 6.5 小结

SFT 用小而精的指令数据教姿态（损失只算回答段）；遗忘三味药（回放/LoRA/短训）；模板一致性是部署原则；与 Prompt/RAG 的分界是“行为固化 vs 知识注入”。下一节：把 SFT 的算力降两个数量级：LoRA。

> **面试视角**：“SFT 的损失怎么算”考 mask 机制（指令段不计 loss、只训回答段，§6.4 的等价于只考回答）。第二题“SFT 数据多少条够”：质量定律（LIMA 的 1k）加 InstructGPT 的 1.3B 胜 175B 判例。“灾难性遗忘怎么治”三味药（回放、LoRA、短训小学习率）。“模板坑”是工程题：训推模板不一致是微调模型部署后掉线的头号原因。开放题“该微调还是该 Prompt”按“行为固化对知识注入”的分界答，并接第 8 章的落地判据。

## 参考文献

1. Zhou C, Liu P, Xu P, et al. LIMA: less is more for alignment[C]//Advances in Neural Information Processing Systems 36. New Orleans: Curran Associates, 2023: 55006-55021.
2. Ouyang L, Wu J, Jiang X, et al. Training language models to follow instructions with human feedback[C]//Advances in Neural Information Processing Systems 35. New Orleans: Curran Associates, 2022: 27730-27744.
3. Wang Y, Kordi Y, Mishra S, et al. Self-instruct: aligning language models with self-generated instructions[C]//Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics. Toronto: ACL, 2023: 13484-13508.
