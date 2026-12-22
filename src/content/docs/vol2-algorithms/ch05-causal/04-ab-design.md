---
title: AB 实验设计与分流
description: 随机化的工程成色：样本量公式的推导与 MDE 的四倍律、CUPED 的方差缩减（含完整推导与真实模拟）、SRM 的卡方检查、分流的三原则与设备/请求之辨、指标三层配齐
---

第 2 节的命题 2.1 说随机化下组间差是 ATE 的无偏估计——但**无偏不等于有用**：样本量不足的实验只是把噪声量得更准。实验的成色由三件事决定：

**灵不灵**（样本量/CUPED）、**匀不匀**（分流/SRM）、

**量什么**（指标三层）。本节逐一配齐（§4.1–§4.4）。

## 4.1 样本量：MDE 的四倍律

双侧 $\alpha=0.05$、功效 $1-\beta=0.8$ 的标准配置下，每组所需样本量的工作公式：

$$
n \approx \frac{16\,\sigma^2}{\delta^2},
\tag{4.1}
$$

$\delta$ 为最小可检测效应（MDE，即“小于它宁可测不出来”的业务决议）、$\sigma^2$ 为单用户指标方差（收入类重尾先 winsorize 再算，否则 $\sigma^2$ 被极端值撑爆）。**四倍律**（图 5-3(a) 对数轴上的陡坡）：MDE 减半 → 样本翻四倍；基线转化率 5%、想测 +0.5 个点（MDE 相对 10%）约需每组 6 万人，想测 +0.25 个点（5%）则 24 万。**“更精细的实验”以平方级流量计价**。反向读同一公式：样本量固定时 MDE 就定了，上线前先问“这个流量我能测到的最小效应是多少、比预期效应小吗”，测不到就别开（纯烧时间）。

![图 5-3 实验灵敏度的两台放大器](./assets/power-cuped.svg)

## 4.2 CUPED：白捡的灵敏度

**控制变量使用预实验度量**（Controlled experiment Using Pre-Existing Data）的思路：把“实验前就存在的个体差异”从指标里减掉。

$$
Y_{\text{cuped}} = Y - \theta\,(X - \mathbb{E}[X]), \qquad \theta = \frac{\mathrm{Cov}(Y, X)}{\mathrm{Var}(X)},
\tag{4.2}
$$

$X$ 通常取**实验前同口径指标**（pre-period metric）。三条性质：组均值不变（$X$ 与分组独立，$\mathbb{E}[Y_{\text{cuped}}]$ 的组间差=原组间差，效应估计不动）；方差缩减比例恰为 $\rho^2 = \mathrm{Corr}(Y,X)^2$；$\theta$ 取回归系数时最优。**收益换算**：pre 指标与目标指标相关 0.8 时方差砍 64%，**等效样本量 2.8 倍**（图 5-3(b) 的真实模拟：方差 1.36 → 0.49）；0.7 时砍半（第 7 卷增长手册的原口径）。工程要点：$X$ 必须来自

**实验开始前**（用了实验期数据即引入前测-处理交互）；新用户没有 pre 指标（退化处理或分层）。

## 4.3 SRM：分流的质检

**样本比例失配**（Sample Ratio Mismatch）：设计 50:50、实际 49.9:50.1 都要报警，卡方拟合检验一步（$\chi^2 = \sum (O_i - E_i)^2/E_i$，$\mathrm{df}{=}1$，$p<0.001$ 即实锤）。**为什么致命**：SRM 说明“随机化失败或数据管道有洞”：两组已不满足第 2 节的命题 2.1 所需的前提，**之后的任何显著都是废纸**。常见肇因：入组逻辑两侧不一致、某端丢日志/超时不入库、新老用户过滤条件不同、缓存串组。纪律：**SRM 检查先于一切结论**，且作为实验平台的自动门禁（第 7 卷的五连排查之首）。

## 4.4 分流设计与指标三层

**分流三原则**：随机且确定（hash（用户 ID + 层盐），同一用户每次同组，复现与追踪的前提）；**同层互斥、跨层正交**（域-层模型：一层内的多个实验抢流量互斥，层间靠不同盐独立正交，是多实验并行的轨制）；**分流单元 = 分析单元**（按设备分流却按请求统计 = 请求相关性制造的假显著）。**设备 vs 请求**：设备分流保证用户体验连续性、可测长期效应，但需 AA 验证无天然差异（且差异随时间漂，工作日/周末不同）；请求分流天然无组差、样本量大，但同一用户时有时无新策略，长期行为实验不可用。

**指标三层**（开工前配齐）：**护栏**（崩溃率、延迟、留存，不可恶化）；**核心**（主效应，决定结论）；**调试**（样本量、SRM、分桶健康，实验自身的体检）。缺护栏的实验是裸奔：主指标涨 2%、崩溃率涨 50% 的“成功”上线即事故。

## 4.5 数值演算示例

**样本量三档**：基线转化率 10%、$\sigma^2 = 0.1\times0.9 = 0.09$。MDE 相对 +20%（$\delta=0.02$）：$n = 16\times0.09/0.0004 = 3600$/组；+10%（$\delta=0.01$）：14400；+5%：57600。**每精细一档，流量翻四倍**（四倍律的直读）。**CUPED 的一步**：$Y$ 方差 1.36、pre 相关 0.8、$\theta = 0.8\times\sqrt{1.36/1}$？按式 (4.2) 设 $\mathrm{Var}(X){=}1$、$\mathrm{Cov}{=}0.93$：$Y_{\text{cuped}}$ 方差 $= 1.36 - 0.93^2/1 = 0.50$，降 63%（$\rho^2 = 0.64$ 的兑现）；等效样本 $= 1.36/0.50 = 2.7$ 倍。**SRM 的卡方**：设计 5000/5000、实际 4950/5050：$\chi^2 = (50^2+50^2)/5000 = 1.0$，$p\approx0.32$（不报）；4950→4900/5100：$\chi^2 = 4.0$，$p\approx0.046$。**千分之二的失衡在十万级样本就足以亮红灯**（$p$ 随样本量线性恶化，SRM 检查对大实验更灵敏）。

## 4.6 小结

样本量公式把“实验值不值”变成开工前的算术（MDE 四倍律）；CUPED 用 pre 指标白捡 2–3 倍灵敏度（$\rho^2$ 的兑现）；SRM 是先于一切结论的门禁；分流三原则与设备/请求之辨划定长期效应的可行域；指标三层护栏先行。下一节处理“读数”的陷阱——显著之后的五连排查。

## 参考文献

1. Kohavi R, Tang D, Xu Y. Trustworthy online controlled experiments: A practical guide to A/B testing[M]. Cambridge: Cambridge University Press, 2020.
2. Deng A, Xu Y, Kohavi R, et al. Improving the sensitivity of online controlled experiments by utilizing pre-experiment data[C]// Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2013.
3. Kohavi R, Deng A, Frasca B, et al. Online controlled experiments at large scale[C]// Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2013.
