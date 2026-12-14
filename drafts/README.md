# 原始素材库（drafts/）

> 2026-12-14 由用户提供并归档，**原样保存未经改写**。
> 这些是知识网站的直接内容底稿，写作时按卡片模板提炼，不直接搬运。

## 文件清单与章节映射

| 编号 | 文件 | 来源笔记 | 映射到网站章节 |
|---|---|---|---|
| 01 | 机器学习总结.md | 损失函数/正则化/评估指标/特征选择/过拟合/样本不均衡/线性回归/LR/FM/FFM/SVM/决策树/集成/AdaBoost/XGBoost/LightGBM/随机森林/无监督/kNN/PCA/EM/CRF与HMM/半监督 | 卷二·第2章 机器学习 |
| 02 | 深度学习总结.md | 卷积/BatchSize/调参/优化算法/BN/pooling/Dropout/激活函数/权重初始化/梯度消失爆炸/搜广推区别/warmup/退火/w2v/FastText/GloVe/ELMO/LSTM/GRU/attention/self-attn/cross-attn/Transformer/Bert/VGG | 卷二·第3章 深度学习 |
| 03 | 因果推断.md | 三层级/Rubin框架/SCM/名词表(ITE/ATE/CATE/ATT/IPW)/方法分类/Meta-learner(S/T/X/R/DR/DML)/uplift树/因果森林/LBCF/深度uplift(DragonNet/DESCN/EFIN/DFCL)/评估(AUUC/Qini)/倾向得分/PSM/IPW/因果纠偏/样本构造/RCT | 卷二·第5章 因果推断 |
| 04 | 广告策略.md | 广告名词(DSP/SSP/ADX/DMP/PMP)/产品形式/pacing/成本控制PID/竞价策略/RTA/oCPC/Nobid/冷启动(四阶段/EE/epsilon-greedy/汤普森/UCB/LinUCB)/基于策略的冷启动/创意优化/混排/广告归因 | 卷三·第6章 搜广推（机制篇） |
| 05 | 广告模型与系统.md | 广告系统架构/竞价系统(召回粗排精排出价)/模型训练pipeline/特征工程/特征优化(Embedding/预处理/交叉/冗余筛选/对照特征)/偏差纠偏(位置/曝光偏差)/SSB/负样本构造/类别不平衡/模型校准(保序回归/Platt/实时校准/PCOC)/转化延迟(DFM/Bi-DEFUSE)/在线学习/AUC与CTR/GAUC/线上线下不一致/AB实验/pcvr评估 | 卷三·第6章 搜广推（全景+建模） |
| 06 | 召回模型.md | 召回层特点/协同过滤/i2i(w2v/Bert)/Graph Embedding(DeepWalk/Node2Vec/EGES/GCN/GraphSAGE)/u2i双塔(DSSM/YouTube/Airbnb)/Faiss/热门打压/bigo召回实践/近邻查找(KDTree/Annoy/HNSW)/召回评估/线上trick | 卷三·第6章 搜广推（召回篇） |
| 07 | 排序模型.md | 精排发展脉络/Wide&Deep/DCN/DeepFM/AFM/NFM/DIN/DIEN/MIMN/SIM/ESMM/MMoE/PLE/ESCM2/DCMT/MTMS/PEPNet/DEI2N/CREAD/连续特征建模 | 卷三·第6章 搜广推（排序篇） |
| 08 | 深度学习推荐系统.md | 推荐系统作用/模型部分/Embedding应用/多角度审视(特征工程/实时性/优化目标/冷启动/EE)/工程实现(数据流Lambda-Kappa/离线训练)/评估(离线/replay/AB/interleaving)/线上高并发服务/redis存储/LSH/模型服务(PMML/TFS) | 卷三·第6章 搜广推（推荐系统工程+实战） |
| 09 | 互联网大厂推荐算法实战.md | 特征工程(物料/用户画像/交叉/偏差特征/缺失值/标准化/平滑消偏/分桶)/Embedding(共享独占/PS参数服务器/FTRL/FM/wide&deep/DeepFM/DCN/AutoInt)/用户行为序列建模(简单pooling/DIN/双层attention/长序列SIM)/召回(倒排/协同过滤/MF/向量化统一框架/双塔细节/GCN召回/PinSage)/粗排重排/多任务多场景(shared-bottom/MMoE/PLE/ESMM/HMoE/STAR)/冷启动(Bandit全家桶/元学习MAML/对比学习)/评估调试(离线AUC-GAUC-NDCG/召回评估/AB/打开黑盒/线上线下不一致) | 卷三·第6章 搜广推（推荐系统工程+实战） |
| 10 | 用户增长.md | 用户生命周期/增长内容/增长模型(AARRR/RARRA/Loops/八卦/6R)/LTV模型(拆解/建模/ZILN/长尾/快手ODMN)/留存率分析/拉新拉活(push/短信/广告/补贴)/虎牙实践(人群定向/RTA/uplift/虚拟回调/素材优选/智能出价/承接策略)/快手LTV应用/淘宝直播增长实践(拉新/承接/促活/召回) | 卷三·第7章 用户增长 |
| 11 | 图机器学习.md | 图类型/应用/GNN可扩展性/PageRank/LPA/Louvain/Leiden/MPNN/GCN/GraphSAGE/GAT | 推荐召回的图方法底稿 |
| 12 | 大模型相关.md | LangChain/DeepSpeed/NoteLLM/PPM | 卷二·第4章 大模型原理（部分）+ 卷三·第8章 |
| 13 | hive知识总结.md | 数据倾斜/sort by系列/内外部表/数据类型/存储格式/UDF三件套/hive优化 | 卷一·第1章 SQL与大数据篇 |
| 14 | spark性能优化.md | Job/Stage/Task/开发调优/资源调优/数据倾斜调优/shuffle调优 | 卷一·第1章 SQL与大数据篇 |
| refs | refs-知乎专栏与论文清单.md | 用户收藏的知乎专栏/论文链接 | 各章参考文献池 |

## 重要发现（影响章节设计，待与用户确认）

用户笔记里**推荐系统有两份完整笔记（08/09）**，深度远超此前"轻量推荐经验"的判断；
另有 **Hive/Spark 大数据工程（13/14）** 不在现行章节结构内。
两者都完全在用户背景内（滴滴取数/特征工程日常），需要讨论是否调整章节结构。
