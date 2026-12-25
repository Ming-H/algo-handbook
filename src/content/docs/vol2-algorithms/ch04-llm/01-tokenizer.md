---
title: Tokenizer
description: 切香肠的三种刀法——BPE 频率合并的构建、WordPiece/SentencePiece/BBPE 的谱系、词表大小的权衡、中文的隐性吃亏与数字理解——模型的输入边界
---

模型不认字只认 ID——**切词策略决定“一个字算几个 token"**，直接关联成本与上下文容量。切法像切香肠：整根不切（词级，词表急剧增长）、切成肉末（字符级，序列过长无语义）、切成片（子词，平衡），BPE 就是”按频率决定切片大小“的那把刀（图 4-1）。

## 1.1 三大子词算法

**BPE（字节对编码）**：从字符起，把语料里**最频繁共现的相邻对**逐步合并成新 token，直到词表封顶：高频词整存、低频词拆件、未见词由件拼装（**无 OOV**）。GPT 系的字节版（BBPE）以 256 字节为底：任何字符（乱码 emoji）都兜得住。**WordPiece**（Bert 系）：同为合并但标准是“合并后语言模型似然提升最大”。**SentencePiece**：把空格当普通字符的语言无关封装（可跑 BPE 或 Unigram），中文/日文几乎必用（中文无天然空格）。

![图 4-1 Tokenizer](./assets/tokenizer.svg)

## 1.2 词表大小与中文的账

**词表权衡**：大 → 同文本 token 少（上下文装更多、生成更快）但 embedding 参数暴涨（词表 × 隐藏维）；小 → 参数省但序列变长。主流 7B–70B 词表 3–15 万。**中文的隐性吃亏**：同义文本中文 token 数常为英文 1.5–2 倍：**上下文有效容量与 API 计费被切走一块**（中文模型自研词表优化的直接动机；工程换算：token ≈ 0.75 英文词 ≈ 1–2 汉字）。

## 1.3 连锁影响

**输出速度**：生成逐 token：切得碎生成就慢。**数字理解**："12345" 一个 token 还是五位拆分直接影响算术能力（逐位拆分是数学任务的常见预处理）。**训推一致**：同权重换 tokenizer 等于换输入分布：**不可热替换**。

谱系收进一张表（合并标准与生态位）：

**表 4-1　子词切词算法谱系对照**

| 算法 | 合并/选择标准 | 代表使用者 | 生态位 |
|---|---|---|---|
| BPE | 相邻对频率最高者优先合并 | GPT 系（字节版 BBPE） | 生成系默认 |
| WordPiece | 合并后语言模型似然提升最大 | Bert 系 | 理解系遗产 |
| Unigram LM | 按似然剪枝词表（多候选采样） | T5、SentencePiece 封装之一 | 正则化的来源 |
| SentencePiece | 语言无关封装（空格入表） | Llama、多语模型 | 中日韩必用 |

历史注记：子词方法来自机器翻译界对罕见词的处理需求，Sennrich 等（2016）把压缩领域的 BPE 引入 NMT 是现代起点；字节级变体（BBPE）由 GPT-2 确立，以 256 个字节为底表，使“任何 UTF-8 串都可切、永不遇 OOV”成为硬保证。当代主流（Llama 3 的 128K 词表、Qwen 的 150K 级）走的是“大词表 + 字节回退”路线：常用语言整词存储（省 token），生僻输入回退字节（保兜底）。

## 1.4 数值演算示例

**BPE 合并的五步**（微型语料）：语料 $\{$"low low lower"$\}$，初始字符集 $\{l,o,w,e,r\}$；频率统计：$(l,o)$ 出现 3 次 → 合并为 "lo"；再统计：$(lo,w)$ 3 次 → "low"；$(e,r)$ 1 → "er"；$(low,er)$ 1 → "lower"；词表生长 $\{l,o,w,e,r,lo,low,er,lower\}$，**高频对逐步长大**（停止条件：词表满或无频次 >1 的对）。**中文的账**：英文 "machine learning" ≈ 2 tokens；中文“机器学习” ≈ 2–4 tokens（取决于词表）；同样一份文档中英对照：中文总 token 多 60%+、API 计费同比例贵。**数字的两种命运**：词表含 "12345"（整存）→ 模型把它当一个符号，位数运算困难；拆成 1,2,3,4,5 → 位数结构显式进入序列（算术任务的推理链以拆分为前提）。

## 1.5 小结

Tokenizer 是模型的输入边界：BPE 频率合并给“子词=压缩最优”的合法性，谱系各占一生态位，词表大小是参数-容量的汇率，中文与数字是切法敏感的两类内容。它决定模型“看见什么”：下一节讲模型怎么从这些 token 学出两种截然不同的能力形态（Bert 与 GPT）。

> **面试视角**：本节考法集中在三处。其一“BPE 的构建过程”即 §1.4 的五步合并手算，考“频率合并”这个机制本身。其二“为什么中文费 token”：工程换算（token ≈ 0.75 英文词 ≈ 1–2 汉字）加自研词表的动机，能报出 1.5–2 倍的量级即到位。其三“词表大小怎么权衡”：参数（词表 × 隐藏维）对上下文容量与生成速度的对账。加分细节是数字切分对算术能力的影响与“训推不可热替换 tokenizer”的部署纪律。

## 参考文献

1. Sennrich R, Haddow B, Birch A. Neural machine translation of rare words with subword units[C]//Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics. Berlin: ACL, 2016: 1715-1725.
2. Schuster M, Nakajima K. Japanese and Korean voice search[C]//2012 IEEE International Conference on Acoustics, Speech and Signal Processing. Kyoto: IEEE, 2012: 5149-5152.
3. Kudo T. Subword regularization: improving neural network translation models with multiple subword candidates[C/OL]//6th International Conference on Learning Representations. 2018. https://arxiv.org/abs/1804.10959.
