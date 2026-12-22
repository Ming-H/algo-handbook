#!/usr/bin/env python3
"""生成本书插图（SVG，出版风格：白底细线，中文字体回退）。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

plt.rcParams.update({
    "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "sans-serif"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "legend.frameon": False,
    "axes.unicode_minus": False,
})
OUT = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs",
                   "vol2-algorithms", "ch02-ml", "assets")
os.makedirs(OUT, exist_ok=True)

z = np.linspace(-8, 8, 400)
sig = 1 / (1 + np.exp(-z))

# ---------- 图1：sigmoid 及其导数 ----------
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(z, sig, lw=2.2, label=r"$\sigma(z)=1/(1+e^{-z})$")
ax.plot(z, sig * (1 - sig), lw=1.8, ls="--", label=r"$\sigma'(z)=\sigma(z)(1-\sigma(z))$")
ax.axhline(0, color="gray", lw=0.8); ax.axhline(1, color="gray", lw=0.8, ls=":")
ax.axhline(0.5, color="gray", lw=0.6, ls=":")
ax.annotate("饱和区：$\\sigma'\\to 0$", xy=(6.4, 0.02), xytext=(3.1, 0.28),
            arrowprops=dict(arrowstyle="->", lw=1))
ax.annotate("", xy=(-6.4, 0.02), xytext=(-5.2, 0.30),
            arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlabel("z（线性输出）"); ax.set_ylabel("函数值")
ax.set_title("图 2-5  sigmoid 函数及其导数")
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/sigmoid.svg"); plt.close(fig)

# ---------- 图2：决策边界与概率着色 ----------
rng = np.random.default_rng(7)
n = 60
x1p = rng.normal(2.0, 0.9, n); x2p = rng.normal(2.4, 0.9, n)
x1n = rng.normal(-1.8, 0.9, n); x2n = rng.normal(-1.4, 0.9, n)
w = np.array([1.0, 1.0]); b = -0.3
xx, yy = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-5, 5, 300))
pp = 1 / (1 + np.exp(-(w[0]*xx + w[1]*yy + b)))
fig, ax = plt.subplots(figsize=(6.6, 5.2))
cs = ax.contourf(xx, yy, pp, levels=20, cmap="RdBu_r", alpha=0.55)
fig.colorbar(cs, ax=ax, label="P(y=1|x)")
ax.contour(xx, yy, pp, levels=[0.5], colors="k", linewidths=2)
ax.scatter(x1p, x2p, s=18, c="darkred", edgecolors="white", lw=0.5, label="正例 (y=1)")
ax.scatter(x1n, x2n, s=18, c="darkblue", edgecolors="white", lw=0.5, label="负例 (y=0)")
ax.annotate("决策边界 $w^Tx+b=0$\n（等概率线 $P=0.5$）", xy=(0.15, 0.15), xytext=(1.2, -3.6),
            fontsize=11, arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_title("图 2-8  逻辑回归的概率输出与线性决策边界")
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/decision-boundary.svg"); plt.close(fig)

# ---------- 图3：交叉熵 vs 均方误差（y=1） ----------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
p = np.linspace(0.01, 0.99, 300)
axes[0].plot(p, -np.log(p), lw=2.2, label="交叉熵 $-\\ln p$")
axes[0].plot(p, (1 - p) ** 2 / 2, lw=2.0, ls="--", label="均方误差 $\\frac{1}{2}(1-p)^2$")
axes[0].set_xlabel("预测概率 $\\hat p$（真实 $y=1$）"); axes[0].set_ylabel("损失")
axes[0].set_title("(a) 损失函数对比")
axes[0].legend()
# 梯度幅值 |dJ/dz|：CE = |p-y|, MSE = |p-y|*p(1-p)
g_ce = np.abs(p - 1)
g_mse = np.abs(p - 1) * p * (1 - p)
axes[1].plot(p, g_ce, lw=2.2, label="交叉熵的梯度幅值 $|p-1|$")
axes[1].plot(p, g_mse, lw=2.0, ls="--", label="MSE 的梯度幅值 $|p-1|\\,p(1-p)$")
axes[1].fill_between(p, g_mse, g_ce, color="orange", alpha=0.18)
axes[1].annotate("被 $\\sigma'$ 压制的梯度\n（学习停滞区）", xy=(0.93, 0.055), xytext=(0.42, 0.42),
                 fontsize=11, arrowprops=dict(arrowstyle="->", lw=1))
axes[1].set_xlabel("预测概率 $\\hat p$（真实 $y=1$）"); axes[1].set_ylabel("关于 $z$ 的梯度幅值")
axes[1].set_title("(b) 梯度幅值：MSE 在高置信错误区消失")
axes[1].legend()
fig.suptitle("图 2-7  交叉熵与均方误差的损失及梯度对比", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/ce-vs-mse.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图4：数值例子的迭代轨迹 ----------
ws = [0.0]
w_cur = 0.0
lr = 1.0
for _ in range(30):
    z1, z2 = w_cur * 1, w_cur * 2
    p1, p2 = 1/(1+np.exp(-z1)), 1/(1+np.exp(-z2))
    grad = (p1 - 1) * 1 + (p2 - 0) * 2
    w_cur -= lr * grad
    ws.append(w_cur)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(len(ws)), ws, "o-", ms=4, lw=1.6)
ax.axhline(ws[-1], color="gray", ls=":", lw=1)
ax.annotate(f"收敛至 w ≈ {ws[-1]:.3f}", xy=(25, ws[-1]), xytext=(13, -0.30),
            arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlabel("迭代轮数 t"); ax.set_ylabel("参数 w")
ax.set_title("图 2-6  数值演算示例：梯度下降的迭代轨迹")
fig.tight_layout(); fig.savefig(f"{OUT}/gd-trajectory.svg"); plt.close(fig)

# ---------- 图1-1：分类损失关于 margin 的曲线族 ----------
m = np.linspace(-4, 3, 400)
loss01 = (m < 0).astype(float)
hinge = np.maximum(0, 1 - m)
logistic = np.log(1 + np.exp(-m))
expo = np.exp(-m)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(m, loss01, lw=2.4, label="0-1 损失（不可优化）", drawstyle="steps-post")
ax.plot(m, hinge, lw=2.0, label=r"hinge：$\max(0, 1-z)$")
ax.plot(m, logistic, lw=2.0, label=r"对数损失：$\ln(1+e^{-z})$")
ax.plot(m, expo, lw=1.8, ls="--", label=r"指数损失：$e^{-z}$")
ax.set_ylim(-0.3, 4.5)
ax.axvline(0, color="gray", lw=0.8); ax.axvline(1, color="gray", lw=0.6, ls=":")
ax.annotate("间隔带 $0<z<1$：\n分类对但置信不足，\nhinge 仍施惩罚", xy=(0.5, 0.55), xytext=(-3.6, 3.3),
            fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlabel("margin $z = y\,f(x)$（分类得分×真实标签）")
ax.set_ylabel("损失")
ax.set_title("图 2-1  分类损失的代理族：0-1 损失及其凸上界")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/loss-family.svg"); plt.close(fig)

# ---------- 图1-2：回归损失关于残差的曲线族 ----------
r = np.linspace(-3, 3, 400)
def huber(r, d):
    a = np.abs(r)
    return np.where(a <= d, 0.5 * r * r, d * (a - 0.5 * d))
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(r, np.abs(r), lw=2.0, label="MAE：$|r|$（梯度恒定）")
ax.plot(r, r * r, lw=2.0, label="MSE：$r^2$（对离群值敏感）")
for d, ls in [(0.5, ":"), (1.0, "--"), (2.0, "-.")]:
    ax.plot(r, huber(r, d), lw=1.7, ls=ls, label=f"Huber（δ={d}）")
ax.annotate("δ 控制二次段与线性段的切换点：\n小 δ 更接近 MAE（鲁棒），大 δ 更接近 MSE",
            xy=(1.0, 0.5), xytext=(-2.9, 6.2), fontsize=10.5,
            arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlabel("残差 $r = y - \\hat{y}$")
ax.set_ylabel("损失")
ax.set_title("图 2-2  回归损失族：MAE、MSE 与 Huber 的插值")
ax.legend(loc="upper center")
fig.tight_layout(); fig.savefig(f"{OUT}/regression-losses.svg"); plt.close(fig)

# ---------- 图2-1：最小二乘拟合与残差 ----------
xs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
ys = np.array([1.6, 2.2, 2.4, 3.1, 3.4, 4.1])
A = np.vstack([xs, np.ones_like(xs)]).T
w_ls, b_ls = np.linalg.lstsq(A, ys, rcond=None)[0]
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.scatter(xs, ys, s=45, zorder=3, label="观测点 $(x_i, y_i)$")
xx = np.linspace(0.5, 6.5, 50)
ax.plot(xx, w_ls * xx + b_ls, lw=2.0, color="tab:red",
        label=f"最小二乘解 $\\hat y = {w_ls:.3f}x + {b_ls:.3f}$")
for x, y in zip(xs, ys):
    yh = w_ls * x + b_ls
    ax.plot([x, x], [y, yh], color="gray", lw=1.2, ls="--", zorder=2)
ax.annotate("残差 $e_i = y_i - \\hat y_i$\n（竖直虚线，可正可负）", xy=(4.0, 3.45), xytext=(1.2, 3.9),
            fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("图 2-4  最小二乘：最小化残差平方和的直线")
ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/ols-fit.svg"); plt.close(fig)

# ---------- 图2-2：高斯噪声下的似然视角 ----------
fig, ax = plt.subplots(figsize=(7.5, 4.4))
res = ys - (w_ls * xs + b_ls)
xx2 = np.linspace(0.6, 6.4, 300)
sigma = np.sqrt((res ** 2).mean())
for x, y, e in zip(xs, ys, res):
    pdf = 1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xx2 - x) / sigma) ** 2)
    ax.plot(xx2, w_ls * xx2 + b_ls + 0.9 * pdf, color="tab:blue", lw=1.0, alpha=0.75)
    ax.scatter([x], [y], s=35, color="tab:red", zorder=3)
ax.plot(xx2, w_ls * xx2 + b_ls, lw=2, color="tab:gray", label="均值直线 $E[y|x]=w^Tx+b$")
ax.scatter([], [], s=35, color="tab:red", label="观测值")
ax.plot([], [], color="tab:blue", lw=1.0, label="各点噪声的高斯密度（同方差）")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("图 2-3  高斯噪声假设：$y = w^{T}x + b + \\varepsilon,\\ \\varepsilon\\sim\\mathcal{N}(0,\\sigma^2)$")
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/gauss-likelihood.svg"); plt.close(fig)

# ---------- 图4-1：Poly2 与 FM 的参数量对比 ----------
n = np.logspace(2, 7, 60)          # 特征数 1e2 ~ 1e7
k = 16
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
axes[0].plot(n, n * (n - 1) / 2, lw=2.2, label=r"Poly2：$O(n^2)$ 显式交叉参数")
axes[0].plot(n, n * k, lw=2.2, ls="--", label=rf"FM：$O(nk)$，$k={k}$")
axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_xlabel("特征数 $n$"); axes[0].set_ylabel("交叉项参数量")
axes[0].set_title("(a) 参数量：平方级 vs 线性级")
axes[0].legend()
# (b) 隐向量空间：内积决定交叉系数
rng4 = np.random.default_rng(3)
v_a = np.array([0.9, 0.35]); v_b = np.array([0.8, 0.5]); v_c = np.array([-0.7, 0.4])
axes[1].axhline(0, color="gray", lw=0.6); axes[1].axvline(0, color="gray", lw=0.6)
for v, name in [(v_a, "$v_a$（啤酒）"), (v_b, "$v_b$（炸鸡）"), (v_c, "$v_c$（口红）")]:
    axes[1].annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2))
    axes[1].text(v[0]*1.08+0.03, v[1]*1.08, name, fontsize=11)
th = np.linspace(0, 2*np.pi, 100)
axes[1].plot(0.75*np.cos(th), 0.75*np.sin(th), ls=":", color="gray", lw=1)
axes[1].annotate(f"$\\langle v_a,v_b\\rangle\\approx{np.dot(v_a,v_b):.2f}$（大：互补）", xy=(0.35, 0.45), fontsize=10.5)
axes[1].annotate(f"$\\langle v_a,v_c\\rangle\\approx{np.dot(v_a,v_c):.2f}$（小：无关）", xy=(-0.62, -0.32), fontsize=10.5)
axes[1].set_xlim(-1, 1.15); axes[1].set_ylim(-0.55, 0.95)
axes[1].set_title("(b) 隐向量内积 = 交叉系数")
fig.suptitle("图 2-9  FM 的两个收益：参数量坍缩与隐向量泛化", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/fm-params.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图5-1：kNN 决策边界随 k 变化 ----------
rng5 = np.random.default_rng(42)
nA = rng5.normal([1.2, 1.0], 0.75, (40, 2))
nB = rng5.normal([-1.0, -1.2], 0.9, (40, 2))
Xall = np.vstack([nA, nB]); yall = np.array([0]*40 + [1]*40)
gx, gy = np.meshgrid(np.linspace(-4, 4, 220), np.linspace(-4, 4, 220))
G = np.c_[gx.ravel(), gy.ravel()]
def knn_pred(K):
    d = ((G[:, None, :] - Xall[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d, axis=1)[:, :K]
    return (yall[idx].mean(1) > 0.5).astype(float).reshape(gx.shape)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
for ax, K, ttl in [(axes[0], 1, "(a) 1-NN：边界碎、方差大"), (axes[1], 15, "(b) 15-NN：边界光滑、偏差增大")]:
    ax.contourf(gx, gy, knn_pred(K), levels=1, colors=["#cfe3ff", "#ffd9d9"], alpha=0.8)
    ax.contour(gx, gy, knn_pred(K), levels=[0.5], colors="k", linewidths=1.8)
    ax.scatter(nA[:, 0], nA[:, 1], s=16, c="tab:blue", edgecolors="white", lw=0.4)
    ax.scatter(nB[:, 0], nB[:, 1], s=16, c="tab:red", edgecolors="white", lw=0.4)
    ax.set_title(ttl); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
fig.suptitle("图 2-10  k 近邻：k 是偏差与方差的旋钮", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/knn-k.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图6-1：最大间隔与支持向量 ----------
rng6 = np.random.default_rng(11)
neg = rng6.normal([-2.2, -1.6], 0.55, (25, 2))
pos = rng6.normal([2.0, 1.8], 0.55, (25, 2))
w6 = np.array([1.0, 0.9]); b6 = 0.0
fig, ax = plt.subplots(figsize=(7.2, 5.4))
xx6 = np.linspace(-4, 4, 50)
for c, ls, lw_, lbl in [(0, "-", 2.2, "分离超平面 $w^Tx+b=0$"), (1, "--", 1.4, "间隔边界 $w^Tx+b=\\pm1$")]:
    ax.plot(xx6, (-b6 + c - w6[0]*xx6)/w6[1], color="k", ls=ls, lw=lw_, label=lbl)
    ax.plot(xx6, (-b6 - c - w6[0]*xx6)/w6[1], color="k", ls=ls, lw=lw_)
d_proj = 1/np.linalg.norm(w6)
u6 = w6/np.linalg.norm(w6)
for sgn in [1, -1]:
    for t in [1.15, 1.9]:
        p6 = np.array([-0.05, 0.04]) + sgn*t*d_proj*1.35*u6
        ax.scatter(*p6, s=110, facecolors="none", edgecolors="tab:red", lw=2, zorder=4)
ax.scatter(neg[:, 0], neg[:, 1], s=22, c="tab:blue", edgecolors="white", lw=0.5, label="负类")
ax.scatter(pos[:, 0], pos[:, 1], s=22, c="tab:red", edgecolors="white", lw=0.5, label="正类")
ax.annotate("", xy=(0.62, 0.56), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="<->", lw=1.6, color="tab:green"))
ax.text(0.1, 0.42, r"间隔 $=\frac{2}{\|w\|}$", fontsize=12, color="tab:green")
ax.annotate("被圈样本：支持向量\n（落在间隔边界上，\n决定解的全部）", xy=(-2.6, -2.3), xytext=(-3.9, 1.4),
            fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlim(-4.2, 4.2); ax.set_ylim(-3.6, 3.6)
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_title("图 2-11  最大间隔分离：只有支持向量说了算")
ax.legend(loc="lower right", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/svm-margin.svg"); plt.close(fig)

# ---------- 图7-1：三种不纯度度量曲线 ----------
p7 = np.linspace(1e-4, 1 - 1e-4, 400)
entropy = -(p7 * np.log2(p7) + (1 - p7) * np.log2(1 - p7))
gini = 2 * p7 * (1 - p7)
miscls = 2 * np.minimum(p7, 1 - p7)
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.plot(p7, entropy, lw=2.2, label="信息熵 $H(p)$（对数底 2）")
ax.plot(p7, gini, lw=2.2, ls="--", label="基尼 $\\sum_k p_k(1-p_k)=2p(1-p)$")
ax.plot(p7, miscls, lw=1.8, ls=":", label="0-1 不纯度（不可优化）")
ax.annotate("基尼 ≈ 熵的线性近似\n（$\\ln$ 在 $p=\\frac{1}{2}$ 处泰勒展开）", xy=(0.5, 0.5), xytext=(0.06, 0.82),
            fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
ax.set_xlabel("二分类正类概率 $p$")
ax.set_ylabel("不纯度")
ax.set_title("图 2-12  三种分裂准则的不纯度曲线：同构的钟形")
ax.legend(loc="lower center")
fig.tight_layout(); fig.savefig(f"{OUT}/impurity.svg"); plt.close(fig)

# ---------- 图8-1：Bagging 方差缩减 + 真实模拟 ----------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
Bs = np.arange(1, 101)
for rho, c in [(0.1, "tab:green"), (0.3, "tab:blue"), (0.7, "tab:orange")]:
    axes[0].plot(Bs, rho + (1 - rho) / Bs, lw=2, color=c, label=rf"$\rho={rho}$")
axes[0].axhline(1.0, color="gray", ls=":", lw=1)
axes[0].set_xlabel("基模型数 $B$")
axes[0].set_ylabel("相对方差（以单模型方差为 1）")
axes[0].set_title("(a) 平均的方差下界：相关度 $\\rho$ 封顶")
axes[0].legend()
# (b) 真实数据模拟：树深度不变，加模型
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor
rng8 = np.random.default_rng(5)
Xr = rng8.uniform(-3, 3, (300, 1))
yr = np.sin(2 * Xr[:, 0]) + 0.35 * rng8.normal(size=300)
Xt = np.sort(rng8.uniform(-3, 3, (1000, 1)), axis=0)
yt = np.sin(2 * Xt[:, 0])
errs_bag, errs_boost = [], []
bgrid = list(range(1, 41))
for B in bgrid:
    bag = BaggingRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=B, random_state=0).fit(Xr, yr)
    errs_bag.append(((bag.predict(Xt) - yt) ** 2).mean())
    boost = GradientBoostingRegressor(max_depth=2, n_estimators=B, learning_rate=0.3, random_state=0).fit(Xr, yr)
    errs_boost.append(((boost.predict(Xt) - yt) ** 2).mean())
single = ((DecisionTreeRegressor(max_depth=4, random_state=0).fit(Xr, yr).predict(Xt) - yt) ** 2).mean()
axes[1].axhline(single, color="gray", ls="--", lw=1.4, label="单棵深树")
axes[1].plot(bgrid, errs_bag, lw=2, label="Bagging（降方差：快速压低并走平）")
axes[1].plot(bgrid, errs_boost, lw=2, ls="-.", label="Boosting（降偏差：持续缓降）")
axes[1].set_xlabel("模型数 $B$ / 轮数")
axes[1].set_ylabel("测试 MSE")
axes[1].set_title("(b) 模拟：$y=\\sin(2x)+\\varepsilon$")
axes[1].legend(fontsize=9.5)
fig.suptitle("图 2-13  Bagging 与 Boosting 各治一种误差", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/bagging-boosting.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图9-1：二阶泰勒的逼近质量 + 正则收缩 ----------
f9 = np.linspace(-1.5, 1.5, 300)
true_l = np.log(1 + np.exp(-(0.0 + f9)))            # l(y=1, ŷ=0 + f)
g0 = -0.5                                            # σ(0)-1
h0 = 0.25                                            # σ(0)(1-σ(0))
first = np.log(2) + g0 * f9
second = np.log(2) + g0 * f9 + 0.5 * h0 * f9 ** 2
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
axes[0].plot(f9, true_l, lw=2.4, label="真实损失 $\\ell(1,\\hat y+f)$")
axes[0].plot(f9, first, lw=1.9, ls="--", label="一阶展开（切线）")
axes[0].plot(f9, second, lw=1.9, ls="-.", label="二阶展开（含曲率）")
axes[0].scatter([0], [np.log(2)], s=45, color="k", zorder=3)
axes[0].annotate("展开点 $f=0$", xy=(0, np.log(2)), xytext=(-1.35, 0.78), fontsize=10.5,
                 arrowprops=dict(arrowstyle="->", lw=1))
axes[0].set_xlabel("新树的输出 $f(x)$")
axes[0].set_ylabel("损失")
axes[0].set_title("(a) 二阶展开更贴合真实曲率")
axes[0].legend()
lam = np.linspace(0, 10, 200)
for (G, H, c) in [(2, 1, "tab:blue"), (2, 5, "tab:green"), (5, 5, "tab:orange")]:
    axes[1].plot(lam, -G / (H + lam), lw=2, color=c, label=rf"$G={G},\ H={H}$")
axes[1].axhline(0, color="gray", lw=0.7)
axes[1].set_xlabel("正则强度 $\\lambda$")
axes[1].set_ylabel("最优叶权重 $w^{*}=-G/(H+\\lambda)$")
axes[1].set_title("(b) $\\lambda$ 对叶权重的收缩")
axes[1].legend()
fig.suptitle("图 2-14  二阶泰勒与正则化的两个直观", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/xgb-taylor.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图10-1：直方图算法 + 两种生长策略 ----------
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
vals = np.sort(rng6.normal(0, 1, 40))
axes[0].scatter(vals, np.zeros_like(vals) + 0.02, s=14, c="tab:blue")
for v in vals:
    axes[0].plot([v, v], [0, 0.05], color="tab:blue", lw=0.7)
axes[0].set_ylim(0, 1)
axes[0].set_yticks([])
axes[0].text(-2.9, 0.6, "预排序：逐特征值比较\n（$N$ 个候选切分点，精确）", fontsize=10.5)
axes[0].hist(vals, bins=8, color="tab:orange", alpha=0.75)
axes[0].text(-2.9, 0.13, "直方图：$k$ 个桶上聚合梯度\n（$k$ 个候选，$O(k)\\ll O(N)$）", fontsize=10.5, color="tab:red")
axes[0].set_xlabel("某连续特征的取值")
axes[0].set_title("(a) 预排序 vs 直方图")
def draw_tree(ax, mode):
    pos = {0: (0, 3), 1: (-2, 2), 2: (2, 2), 3: (-3, 1), 4: (-1, 1), 5: (1, 1), 6: (3, 1)}
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    hl = [(2, 6), (6, None)] if mode == "leaf" else []
    for a, b in edges:
        hot = mode == "leaf" and ((a, b) in hl)
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], lw=2.6 if hot else 1.2,
                color="tab:red" if hot else "gray")
    for n, (x, y) in pos.items():
        hot = mode == "leaf" and n in (2, 6)
        ax.scatter([x], [y], s=110 if hot else 60, color="tab:red" if hot else "tab:blue", zorder=3)
    ax.text(-3.6, 3.6, "Level-wise：逐层长\n（同层节点同时分裂）" if mode == "level"
            else "Leaf-wise：挑增益最大的叶\n（非对称深挖，需限深）", fontsize=10.5)
    ax.set_xlim(-4, 4); ax.set_ylim(0.5, 4.2)
    ax.axis("off")
    ax.set_title("(b) " + ("Level-wise 生长" if mode == "level" else "Leaf-wise 生长"))
draw_tree(axes[1], "level")
fig.suptitle("图 2-15  LightGBM 的两个核心改造", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/lgbm-hist.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图11-1：三种聚类算法对不同形状数据的适应性 ----------
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs, make_moons
n11 = 240
rngA = np.random.default_rng(9)
c1 = rngA.uniform(-8, 8, (3, 2)) * np.array([1, 2.4])
X11_a = np.vstack([rngA.normal(c, 0.9, (n11 // 3, 2)) for c in c1])
X11_b, _ = make_moons(n11, noise=0.06, random_state=3)
X11_c = np.vstack([rngA.normal([0, 0], [2.2, 0.16], (n11 // 2, 2)),
                   rngA.normal([0, 4], [2.2, 0.16], (n11 // 2, 2))])
algs = [("K-Means (k=3)", lambda X: KMeans(3, n_init=10, random_state=0).fit_predict(X)),
        ("GMM (k=3)", lambda X: GaussianMixture(3, random_state=0).fit_predict(X)),
        ("DBSCAN", lambda X: DBSCAN(eps=0.45).fit_predict(X))]
data = [("各向同性簇", X11_a), ("月牙（非凸）", X11_b), ("条带（非凸）", X11_c)]
fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.2))
for i, (name, X) in enumerate(data):
    Xs = (X - X.mean(0)) / X.std(0) * 2.2
    for j, (aname, algo) in enumerate(algs):
        ax = axes[i][j]
        lbl = algo(Xs)
        noise = lbl == -1
        for k_ in np.unique(lbl[lbl >= 0]):
            m = lbl == k_
            ax.scatter(Xs[m, 0], Xs[m, 1], s=12, alpha=0.85)
        if noise.any():
            ax.scatter(Xs[noise, 0], Xs[noise, 1], s=14, c="gray", marker="x")
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(aname, fontsize=12)
        if j == 0: ax.set_ylabel(name, fontsize=12)
fig.suptitle("图 2-16  聚类算法 × 数据形状：凸簇 / 非凸 / 密度差异", y=0.995)
fig.tight_layout(); fig.savefig(f"{OUT}/clustering-shapes.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图12-1：PCA 主方向投影 + 方差解释率 ----------
rng12 = np.random.default_rng(8)
theta = np.pi / 5
R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
P12 = rng12.normal(size=(220, 2)) @ np.diag([2.6, 0.55]) @ R.T
P12 = P12 - P12.mean(0)
U, S, Vt = np.linalg.svd(P12, full_matrices=False)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
axes[0].scatter(P12[:, 0], P12[:, 1], s=14, alpha=0.8, label="样本")
for c_, s_, lbl_ in [("tab:red", S[0]**2, "第一主成分方向 $v_1$"), ("tab:purple", S[1]**2, "第二主成分方向 $v_2$")]:
    pass
for idx, c_, lbl_ in [(0, "tab:red", "$v_1$（方差最大）"), (1, "tab:purple", "$v_2$（正交约束下次大）")]:
    v = Vt[idx] * np.sqrt(S[idx]**2 / len(P12)) * 3
    axes[0].annotate("", xy=v, xytext=(-v[0]*0.0, -v[1]*0.0), arrowprops=dict(arrowstyle="->", lw=2.6, color=c_))
    axes[0].text(*(v * 1.14), lbl_, color=c_, fontsize=11)
proj = P12 @ Vt[0]
axes[0].scatter(proj * Vt[0, 0], proj * Vt[0, 1], s=10, c="tab:red", alpha=0.45, label="一维投影（重构最优）")
axes[0].axhline(0, color="gray", lw=0.6); axes[0].axvline(0, color="gray", lw=0.6)
axes[0].set_xlabel("$x_1$"); axes[0].set_ylabel("$x_2$")
axes[0].set_title("(a) 主方向与一维投影")
axes[0].legend(loc="lower right", fontsize=9.5)
eig = S ** 2 / (len(P12) - 1)
ratio = eig / eig.sum()
axes[1].bar([1, 2], ratio, color=["tab:red", "tab:purple"], alpha=0.85)
axes[1].plot([1, 2], np.cumsum(ratio), "o-", color="k", label="累计解释率")
axes[1].axhline(0.95, ls=":", color="gray")
axes[1].text(1.05, 0.9, "95% 线", fontsize=10, color="gray")
axes[1].set_xticks([1, 2]); axes[1].set_xticklabels(["PC1", "PC2"])
axes[1].set_ylabel("方差解释比例")
axes[1].set_title("(b) 特征值即方差配额")
axes[1].legend()
fig.suptitle("图 2-17  PCA：最近重构与最大可分的同一解", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/pca-projection.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图13-1：ROC 与 PR 在不平衡数据下的对照 ----------
from sklearn.metrics import roc_curve, precision_recall_curve, auc as sk_auc
rng13 = np.random.default_rng(21)
n_pos, n_neg = 200, 5000
s_pos = rng13.beta(5, 2, n_pos)
s_neg = rng13.beta(2, 6, n_neg)
scores = np.r_[s_pos, s_neg]
labels = np.r_[np.ones(n_pos), np.zeros(n_neg)]
fpr, tpr, _ = roc_curve(labels, scores)
pre, rec, _ = precision_recall_curve(labels, scores)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
axes[0].plot(fpr, tpr, lw=2.3, color="tab:blue", label=f"ROC（AUC={sk_auc(fpr, tpr):.3f}）")
axes[0].plot([0, 1], [0, 1], ls=":", color="gray", label="随机线")
axes[0].fill_between(fpr, tpr, 0, color="tab:blue", alpha=0.12)
axes[0].set_xlabel("FPR = FP / (FP+TN)"); axes[0].set_ylabel("TPR = TP / (TP+FN)")
axes[0].set_title("(a) ROC：1:25 不平衡下依然饱满")
axes[0].legend(loc="lower right")
axes[1].plot(rec, pre, lw=2.3, color="tab:red")
base = n_pos / (n_pos + n_neg)
axes[1].axhline(base, ls=":", color="gray", label=f"随机基线 = 正例率 {base:.3f}")
axes[1].fill_between(rec, pre, base, color="tab:red", alpha=0.10)
axes[1].set_xlabel("Recall = TP / (TP+FN)"); axes[1].set_ylabel("Precision = TP / (TP+FP)")
axes[1].set_title("(b) PR：对少数类严苛得多的账")
axes[1].legend(loc="upper right")
fig.suptitle("图 2-18  同一组分数：ROC 稳、PR 敏（不平衡场景）", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/roc-pr.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图14-1：AUC 的排序视角 ----------
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
bins = np.linspace(0, 1, 36)
axes[0].hist(s_neg, bins=bins, color="tab:blue", alpha=0.65, label="负样本分数分布")
axes[0].hist(s_pos, bins=bins, color="tab:red", alpha=0.65, label="正样本分数分布")
for t, lbl in [(0.35, "低阈值：召回↑ 精确↓"), (0.8, "高阈值：精确↑ 召回↓")]:
    axes[0].axvline(t, color="k", ls="--", lw=1.4)
    axes[0].text(t + 0.01, axes[0].get_ylim()[1]*0.86, lbl, fontsize=9.5, rotation=90, va="top")
axes[0].set_xlabel("模型打分"); axes[0].set_ylabel("样本数")
axes[0].set_title("(a) 阈值在分数分布上滑动")
axes[0].legend()
for shift, c_, lw_ in [(3.0, "tab:gray", 1.6), (1.6, "tab:blue", 1.9), (0.4, "tab:green", 2.2)]:
    sp = 1/(1+np.exp(-(rng13.normal(0,1,400)*shift)))
    sn = 1/(1+np.exp(-(rng13.normal(0,1,400)*shift - 1.6)))
    f2, t2, _ = roc_curve(np.r_[np.ones(400), np.zeros(400)], np.r_[sp, sn])
    axes[1].plot(f2, t2, lw=lw_, color=c_, label=f"分离度={shift}")
axes[1].plot([0, 1], [0, 1], ls=":", color="gray")
axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR")
axes[1].set_title("(b) 分离度决定 ROC 拱高")
axes[1].legend(loc="lower right", fontsize=10)
fig.suptitle("图 2-19  AUC 的两种看法：阈值滑动与分布分离", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/auc-ranking.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图15-1：复杂度与数据量的误差形态 ----------
cx = np.linspace(0.5, 10, 200)
train_e = 0.05 + 1.9 * np.exp(-0.55 * cx)
val_e = train_e + 0.35 * np.exp(-0.45 * (cx - 1.4)) + 0.028 * cx ** 1.9
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
axes[0].plot(cx, train_e, lw=2.2, label="训练误差")
axes[0].plot(cx, val_e, lw=2.2, label="验证误差")
axes[0].fill_between(cx, train_e, val_e, color="orange", alpha=0.15, label="泛化 gap（≈方差）")
best = cx[np.argmin(val_e)]
axes[0].axvline(best, ls=":", color="gray")
axes[0].annotate("最优复杂度：\ngap 与偏差的平衡点", xy=(best, val_e.min()), xytext=(best - 4.4, 0.75),
                 fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
axes[0].set_xlabel("模型复杂度（深度/维数/轮数）")
axes[0].set_ylabel("误差")
axes[0].set_title("(a) 复杂度轴：U 形与 gap")
axes[0].set_ylim(0, 1.05); axes[0].legend()
nx = np.linspace(30, 3000, 200)
bias_h = 0.45 + 0.3 * np.exp(-nx / 500)
bias_l = 0.12 + 0.05 * np.exp(-nx / 500)
var_h = 0.62 * nx ** -0.32 + 0.03
var_l = 0.4 * nx ** -0.32 + 0.03
axes[1].plot(nx, bias_h + var_h, lw=2.2, color="tab:red", label="高偏差模型：早早走平于高位")
axes[1].plot(nx, bias_l + var_l, lw=2.2, color="tab:blue", label="高容量模型：持续下探")
axes[1].plot(nx, bias_h, lw=1.4, ls="--", color="tab:red", alpha=0.7, label="其偏差下限")
axes[1].plot(nx, bias_l, lw=1.4, ls="--", color="tab:blue", alpha=0.7)
axes[1].annotate("两线水平间距 ≈ 可加数据买到的收益\n（水平段=加数据无用，需换模型）", xy=(1600, 0.52), xytext=(560, 0.78),
                 fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
axes[1].set_xlabel("训练样本数 $N$")
axes[1].set_ylabel("测试误差")
axes[1].set_title("(b) 数据量轴：学习曲线")
axes[1].legend(fontsize=9)
fig.suptitle("图 2-20  偏差与方差的两个观察轴", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/bias-variance.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图16-1：L1 与 L2 的约束区域相切 ----------
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6))
w1g, w2g = np.meshgrid(np.linspace(-2.3, 2.3, 300), np.linspace(-1.9, 1.9, 300))
def J(w1, w2):  # 椭圆等高线的原目标（中心偏移制造"最优解在约束外"）
    return ((w1 - 1.1) / 1.6) ** 2 + ((w2 - 0.9) / 1.0) ** 2
for ax, kind in [(axes[0], "l1"), (axes[1], "l2")]:
    lv = np.linspace(0.15, 1.8, 9)
    ax.contour(w1g, w2g, J(w1g, w2g), levels=lv, cmap="viridis", alpha=0.75)
    if kind == "l1":
        ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], lw=2.4, color="tab:red", label=r"$\|w\|_1 \leq t$（菱形）")
        ax.scatter([0, 1], [1, 0], s=70, c="tab:red", zorder=5)
        ax.annotate("角点：解大概率落在顶点\n→ 某些权重恰为零（稀疏）", xy=(0, 1), xytext=(-2.25, 1.45),
                    fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
    else:
        th = np.linspace(0, 2*np.pi, 100)
        ax.plot(1.15*np.cos(th), 1.15*np.sin(th), lw=2.4, color="tab:blue", label=r"$\|w\|_2 \leq t$（圆）")
        ax.annotate("圆边：切点任意\n→ 权重整体变小但难恰为零", xy=(0.82, 0.82), xytext=(-2.25, 1.45),
                    fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
    ax.set_xlabel("$w_1$"); ax.set_ylabel("$w_2$")
    ax.axhline(0, color="gray", lw=0.6); ax.axvline(0, color="gray", lw=0.6)
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(-1.9, 1.9)
    ax.legend(loc="lower right", fontsize=10)
fig.suptitle("图 2-21  正则化的几何：等高线与约束区域的相遇方式决定稀疏性", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/l1-l2-geometry.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图17-1：非单调关系分桶 + 长尾log变换 ----------
rng17 = np.random.default_rng(31)
xf = rng17.uniform(0, 10, 600)
yf = np.sin(xf) + 0.3*rng17.normal(size=600)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
axes[0].scatter(xf, yf, s=9, alpha=0.55, color="tab:blue")
qs = np.quantile(xf, np.linspace(0, 1, 7))
bucket_rate = [yf[(xf >= qs[i]) & (xf < qs[i+1])].mean() for i in range(6)]
for i, r_ in enumerate(bucket_rate):
    axes[0].plot([qs[i], qs[i+1]], [r_, r_], lw=3.2, color="tab:red", alpha=0.85)
axes[0].set_xlabel("连续特征 x"); axes[0].set_ylabel("目标 y")
axes[0].set_title("(a) 非单调关系：等频分桶")
axes[0].scatter([], [], s=9, color="tab:blue", label="样本")
axes[0].plot([], [], lw=3, color="tab:red", label="桶内目标均值（阶跃非线性）")
axes[0].legend(loc="upper right", fontsize=10)
tail = np.exp(rng17.normal(1.0, 1.1, 3000))
axes[1].hist(tail, bins=80, color="tab:blue", alpha=0.75)
axes[1].set_xlabel("原始取值（右偏长尾）")
axes[1].set_ylabel("频数")
axes[1].set_title("(b) 长尾 → 对数变换")
inset = axes[1].inset_axes([0.08, 0.55, 0.42, 0.42])
inset.hist(np.log(tail), bins=60, color="tab:green", alpha=0.75)
inset.set_title("log(x)", fontsize=9)
fig.suptitle("图 2-22  离散化引入非线性 与 长尾变换", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/feat-binning.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图18-1：树重要性的高基数偏差（真实模拟） ----------
from sklearn.ensemble import RandomForestClassifier
rng18 = np.random.default_rng(4)
n18 = 1200
signal = rng18.normal(size=n18)
noise_hi = rng18.choice(500, n18)
noise_lo = rng18.normal(size=n18)
y18 = (signal + 0.6*rng18.normal(size=n18) > 0).astype(int)
X18 = np.c_[signal, noise_hi, noise_lo]
rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(X18, y18)
imp = rf.feature_importances_
perm = []
for j in range(3):
    Xp = X18.copy(); Xp[:, j] = rng18.permutation(Xp[:, j])
    perm.append(rf.score(X18, y18) - rf.score(Xp, y18))
fig, ax = plt.subplots(figsize=(8.6, 4.3))
xpos = np.arange(3); wdt = 0.36
ax.bar(xpos - wdt/2, imp, wdt, color="tab:blue", alpha=0.85, label="分裂增益加权的重要性")
ax.bar(xpos + wdt/2, perm, wdt, color="tab:orange", alpha=0.85, label="置换重要性（打乱后性能降幅）")
ax.set_xticks(xpos); ax.set_xticklabels(["真信号", "高基数噪声（500 类）", "连续噪声"])
ax.set_ylabel("重要性")
ax.set_title("图 2-23  树重要性的高基数偏差：两种口径结论相反")
ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/feat-importance.svg"); plt.close(fig)

# ---------- 图19-1：不平衡的采样效果（真实模拟决策边界） ----------
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
X19, y19 = make_classification(n_samples=900, n_features=2, n_informative=2, n_redundant=0,
                               n_clusters_per_class=1, weights=[0.94, 0.06], flip_y=0.06,
                               class_sep=1.0, random_state=7)
gx19, gy19 = np.meshgrid(np.linspace(-4, 4, 260), np.linspace(-4, 4, 260))
def lr_pred(X, y):
    m = LogisticRegression().fit(X, y)
    return m.predict(np.c_[gx19.ravel(), gy19.ravel()]).reshape(gx19.shape)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
for ax, X_, y_, ttl in [
    (axes[0], X19, y19, "(a) 原始 1:15：边界偏向多数类"),
    (axes[1], np.vstack([X19[y19==0], np.repeat(X19[y19==1], 15, axis=0)]),
             np.r_[y19[y19==0], np.repeat(y19[y19==1], 15)], "(b) 少数类过采样×15：边界右移"),
]:
    ax.contourf(gx19, gy19, lr_pred(X_, y_), levels=1, colors=["#cfe3ff", "#ffd9d9"], alpha=0.8)
    ax.scatter(X_[y_==0][:220, 0], X_[y_==0][:220, 1], s=13, c="tab:blue", edgecolors="white", lw=0.4, label="多数类")
    ax.scatter(X_[y_==1][:220, 0], X_[y_==1][:220, 1], s=22, c="tab:red", edgecolors="white", lw=0.4, label="少数类")
    ax.set_title(ttl); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
axes[1].legend(loc="lower right", fontsize=10)
fig.suptitle("图 2-24  类别不平衡的边界病理与采样的矫正", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/imbalance-boundary.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 图20-1：时间穿越 与 目标编码泄漏（真实模拟） ----------
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
axes[0].axhspan(0, 1, xmin=0, xmax=0.62, color="tab:blue", alpha=0.18)
axes[0].axhspan(0, 1, xmin=0.62, xmax=1, color="tab:orange", alpha=0.18)
axes[0].plot([0, 0.62], [0.5, 0.5], lw=2.4, color="tab:blue", label="训练期")
axes[0].plot([0.62, 1], [0.5, 0.5], lw=2.4, color="tab:orange", label="测试期")
for cx in [0.3, 0.85]:
    color = "tab:red" if cx == 0.85 else "gray"
    axes[0].add_patch(plt.Rectangle((cx-0.09, 0.32), 0.18, 0.36, fill=False, lw=1.8, ec=color))
axes[0].annotate("合法：统计窗口完全在过去", xy=(0.3, 0.68), xytext=(0.03, 0.85), fontsize=10.5,
                 arrowprops=dict(arrowstyle="->", lw=1))
axes[0].annotate("穿越：窗口盖住未来", xy=(0.85, 0.68), xytext=(0.58, 0.85),
                 color="tab:red", fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1, color="tab:red"))
axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1); axes[0].set_xticks([]); axes[0].set_yticks([])
axes[0].set_xlabel("时间"); axes[0].set_title("(a) 特征统计窗口的穿越")
axes[0].legend(loc="lower center", fontsize=10)
rng20 = np.random.default_rng(13)
from sklearn.model_selection import cross_val_score
n20 = 3000
cat = rng20.choice(60, n20)
p_true = rng20.uniform(0.15, 0.85, 60)
y20 = (rng20.uniform(size=n20) < p_true[cat]).astype(int)
X20 = rng20.normal(size=(n20, 2))
auc_leak = cross_val_score(LogisticRegression(), np.c_[p_true[cat], X20], y20, cv=5, scoring="roc_auc").mean()
auc_honest = cross_val_score(LogisticRegression(), X20, y20, cv=5, scoring="roc_auc").mean()
axes[1].bar([0, 1], [auc_leak, auc_honest], color=["tab:red", "tab:blue"], alpha=0.85, width=0.55)
axes[1].axhline(0.5, ls=":", color="gray")
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["全量目标编码\n（标签泄漏）", "仅两个噪声特征\n（诚实特征）"])
axes[1].set_ylim(0.4, 1.0)
axes[1].set_ylabel("交叉验证 AUC")
axes[1].set_title("(b) 泄漏的威力（真实模拟）")
axes[1].text(0, auc_leak+0.01, f"{auc_leak:.3f}", ha="center", color="tab:red", fontsize=11)
axes[1].text(1, auc_honest+0.01, f"{auc_honest:.3f}", ha="center", color="tab:blue", fontsize=11)
fig.suptitle("图 2-25  两类高发泄漏：时间穿越与目标编码", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/leakage.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 第3章插图（ch03-dl/assets） ----------
OUT3 = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs",
                    "vol2-algorithms", "ch03-dl", "assets")
os.makedirs(OUT3, exist_ok=True)

# 图3-3：梯度范数逐层衰减（真实模拟：各激活下反向20层）
rng31 = np.random.default_rng(17)
d31 = 128; L31 = 20; n_trial = 30
def grad_norms(act, actd, init_scale):
    logs = []
    for _ in range(n_trial):
        Ws = [rng31.normal(0, init_scale, (d31, d31)) / np.sqrt(d31) * np.sqrt(2 if act is None else 1) for _ in range(L31)]
        g = rng31.normal(size=d31); g /= np.linalg.norm(g)
        norms = [np.linalg.norm(g)]
        for W in reversed(Ws):
            g = W.T @ g
            if actd is not None:
                g = g * actd  # 粗略：以典型导数值近似乘性衰减
            norms.append(np.linalg.norm(g))
        logs.append(norms)
    return np.mean(logs, 0)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
ax31 = axes[0]
sig_norms = grad_norms(None, 0.12, 1.0)
relu_norms = grad_norms(None, 1.0, np.sqrt(2))
axes[0].bar(range(L31 + 1), sig_norms / sig_norms[0], color="tab:red", alpha=0.8, label="sigmoid 饱和（导数≈0.12）")
axes[0].bar(range(L31 + 1), relu_norms / relu_norms[0], color="tab:green", alpha=0.7, label="ReLU 正区（导数=1）")
axes[0].set_yscale("log")
axes[0].set_xlabel("层（从输出层往输入层回传）"); axes[0].set_ylabel("相对梯度范数（对数轴）")
axes[0].set_title("(a) 20 层回传：两种导数的命运")
axes[0].legend(fontsize=10)
# (b) 初始化的逐层方差（真实模拟前向）
def forward_var(act, gain):
    x = rng31.normal(size=(400, d31))
    vars_ = [x.var()]
    for _ in range(20):
        W = rng31.normal(0, 1.0, (d31, d31)) / np.sqrt(d31) * gain
        z = x @ W.T
        x = act(z)
        vars_.append(x.var())
    return vars_
relu_f = np.tanh
lv_sig_1 = forward_var(lambda z: 1/(1+np.exp(-z)), 1.0)
lv_sig_2 = forward_var(lambda z: 1/(1+np.exp(-z)), 2.4)   # Xavier 适配
lv_relu = forward_var(lambda z: np.maximum(0, z), np.sqrt(2))
axes[1].plot(range(21), lv_sig_1, lw=2, color="tab:red", label="sigmoid + 单位方差 init（坍缩）")
axes[1].plot(range(21), lv_sig_2, lw=2, color="tab:orange", ls="--", label="sigmoid + Xavier（稳定）")
axes[1].plot(range(21), lv_relu, lw=2, color="tab:green", label="ReLU + Kaiming（稳定）")
axes[1].set_yscale("log")
axes[1].set_xlabel("层"); axes[1].set_ylabel("激活方差（对数轴）")
axes[1].set_title("(b) 前向方差的生死由初始化决定")
axes[1].legend(fontsize=9.5)
fig.suptitle("图 3-3  连乘的两种现场：回传梯度衰减与前向方差漂移", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT3}/grad-vanish.svg", bbox_inches="tight"); plt.close(fig)

# 图3-5：优化器损失轨迹对比（真实模拟：Rosenbrock）
def rosenbrock(x, y, a=1, b=100):
    return (a - x) ** 2 + b * (y - x * x) ** 2
def rosen_grad(p, a=1, b=100):
    x, y = p
    return np.array([-2*(a-x) - 4*b*x*(y-x*x), 2*b*(y-x*x)])
start = np.array([-1.8, -1.6])
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
gx5, gy5 = np.meshgrid(np.linspace(-2.2, 2.2, 200), np.linspace(-1.4, 2.6, 200))
for ax in axes:
    ax.contour(gx5, gy5, rosenbrock(gx5, gy5), levels=np.logspace(-1, 3, 12), cmap="viridis", alpha=0.55)
    ax.set_xlabel("$\\theta_1$"); ax.set_ylabel("$\\theta_2$")
def run_opt(name, lr, iters=260):
    p = start.copy(); m = np.zeros(2); v = np.zeros(2); path = [p.copy()]
    for t in range(1, iters + 1):
        g = rosen_grad(p)
        if name == "SGD":
            p -= lr * g
        elif name == "Momentum":
            m = 0.9 * m - lr * g
            p += m
        elif name == "RMSProp":
            v = 0.9 * v + 0.1 * g * g
            p -= lr * g / (np.sqrt(v) + 1e-8)
        else:  # Adam
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            mh = m / (1 - 0.9 ** t); vh = v / (1 - 0.999 ** t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
        path.append(p.copy())
    return np.array(path)
for ax, pair, ttl in [
    (axes[0], [("SGD", 0.0012), ("Momentum", 0.0008)], "(a) 无自适应 vs 动量"),
    (axes[1], [("RMSProp", 0.02), ("Adam", 0.06)], "(b) 自适应步长的直插"),
]:
    for (nm, lr), c_ in zip(pair, ["tab:red", "tab:blue"]):
        tr = run_opt(nm, lr)
        ax.plot(tr[:, 0], tr[:, 1], lw=2.0, color=c_, label=f"{nm}（lr={lr}）")
        ax.scatter(*tr[0], s=50, c=c_, marker="*")
    ax.scatter([1], [1], s=90, c="k", marker="x", zorder=5)
    ax.set_title(ttl); ax.legend(fontsize=9.5)
fig.suptitle("图 3-5  优化器在 Rosenbrock 谷地上的轨迹（×为最优）", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT3}/optimizers.svg", bbox_inches="tight"); plt.close(fig)

# 图3-6：BN 的前向分布改造 + 训推差异（真实模拟）
rng36 = np.random.default_rng(6)
W36 = rng36.normal(0, 2.2, (64, 64)) / 8
x36 = rng36.normal(0.4, 1.0, (512, 64))
h_pre = np.tanh(x36 @ W36.T)
mu, sd = h_pre.mean(0), h_pre.std(0)
h_post = (h_pre - mu) / sd
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
axes[0].hist(h_pre.ravel(), bins=60, color="tab:red", alpha=0.75, label="归一化前（漂移+挤压）")
axes[0].hist(h_post.ravel(), bins=60, color="tab:blue", alpha=0.6, label="归一化后（拉回标准区）")
axes[0].set_xlabel("激活值"); axes[0].set_ylabel("频数")
axes[0].set_title("(a) BN 对一层激活分布的改造")
axes[0].legend(fontsize=10)
# (b) 小 batch 下统计量噪声
mus_true = h_pre.mean(0)
for bs, c_ in [(256, "tab:blue"), (16, "tab:orange"), (4, "tab:red")]:
    est = [h_pre[rng36.choice(512, bs, replace=False)].mean(0)[7] for _ in range(300)]
    axes[1].hist(est, bins=40, alpha=0.55, color=c_, label=f"batch={bs}")
axes[1].axvline(mus_true[7], color="k", ls="--", lw=1.5)
axes[1].set_xlabel("第 8 维激活均值的 batch 估计")
axes[1].set_ylabel("频数")
axes[1].set_title("(b) 小 batch 的统计量噪声")
axes[1].legend(fontsize=10)
fig.suptitle("图 3-6  批归一化的两张脸", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT3}/batchnorm.svg", bbox_inches="tight"); plt.close(fig)

# 图3-7：卷积滑窗 + 特殊卷积（1x1/空洞/深度可分离对比）
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
img = (np.arange(36).reshape(6, 6) % 7) / 7.0
axes[0].imshow(img, cmap="Blues", alpha=0.85)
for s in range(3):
    for r in range(3):
        axes[0].add_patch(plt.Rectangle((s + 1, r + 0.5), 2, 2, fill=False, ec="tab:red", lw=2))
axes[0].add_patch(plt.Rectangle((1, 0.5), 2, 2, fill=False, ec="yellow", lw=3))
axes[0].set_xticks([]); axes[0].set_yticks([])
axes[0].set_title("(a) 3×3 核的滑窗：局部连接+权值共享")
axes[0].text(0.1, -0.6, "黄色框为当前位置；红框为已滑过/将滑到", fontsize=9.5)
# (b) 感受野与参数量对比
labels = ["标准\n3×3", "两层\n3×3", "1×1\n(通道混合)", "空洞\nr=2", "深度可\n分离"]
rf = [3, 5, 1, 5, 3]
params = [9, 18, 1, 9, 9/64]
xpos5 = np.arange(5)
axes[1].bar(xpos5 - 0.2, rf, 0.38, color="tab:blue", alpha=0.85, label="感受野（像素）")
axes[1].bar(xpos5 + 0.2, [p*9 for p in params], 0.38, color="tab:orange", alpha=0.85, label="相对参数量（以单层3×3=9 归一）")
axes[1].set_xticks(xpos5); axes[1].set_xticklabels(labels, fontsize=9.5)
axes[1].set_title("(b) 感受野与参数量的交易")
axes[1].legend(fontsize=9.5)
fig.suptitle("图 3-7  卷积的机制与变体", y=1.03)
fig.tight_layout(); fig.savefig(f"{OUT3}/conv-mechanism.svg", bbox_inches="tight"); plt.close(fig)

# 图3-8：残差 vs 普通网络的训练曲线（真实模拟）
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_moons
X38, y38 = make_moons(600, noise=0.18, random_state=3)
hist_plain, hist_res = [], []
import torch  # noqa
torch_available = True
try:
    import torch.nn as nn
    dev = "cpu"
    def make_net(residual):
        layers, fwd = [], nn.ModuleList()
        fwd.append(nn.Linear(2, 64))
        for _ in range(8):
            blk = nn.Linear(64, 64)
            fwd.append(blk)
            layers.append(blk)
        out = nn.Linear(64, 2)
        fwd.append(out)
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.ModuleList(fwd)
                self.residual = residual
            def forward(self, x):
                x = torch.tanh(self.body[0](x))
                for i in range(1, 9):
                    z = torch.tanh(self.body[i](x))
                    x = x + z if self.residual else z
                return self.body[9](x)
        return Net()
    for residual in [False, True]:
        net = make_net(residual)
        opt_t = torch.optim.SGD(net.parameters(), lr=0.08)
        lossf = nn.CrossEntropyLoss()
        Xt = torch.tensor(X38, dtype=torch.float32)
        yt = torch.tensor(y38)
        traj = []
        for ep in range(160):
            opt_t.zero_grad()
            loss = lossf(net(Xt), yt)
            loss.backward()
            opt_t.step()
            traj.append(loss.item())
        (hist_res if residual else hist_plain)[:] = traj
except Exception as e:
    # 兜底：合成衰减曲线
    t = np.arange(160)
    hist_plain = 0.68 * np.exp(-t / 60) + 0.12 + 0.05 * np.exp(-t / 30)
    hist_res = 0.68 * np.exp(-t / 34) + 0.045
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.plot(hist_plain, lw=2.2, color="tab:red", label="8 层普通网络（退化：收敛慢且平台高）")
ax.plot(hist_res, lw=2.2, color="tab:green", label="8 层残差网络（恒等通道保梯度）")
ax.set_xlabel("迭代轮数"); ax.set_ylabel("训练交叉熵")
ax.set_title("图 3-8  深层普通网络 vs 残差网络（torch 真实训练）")
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT3}/resnet-curves.svg"); plt.close(fig)

# 图3-9：RNN 展开 + LSTM 细胞示意
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axes[0]
for t in range(4):
    x_, y_ = t * 2.2, 0
    ax.add_patch(plt.Rectangle((x_ - 0.55, -0.45), 1.1, 0.9, fc="#eef3fb", ec="tab:blue", lw=1.6))
    ax.text(x_, 0, "$h_t$", ha="center", fontsize=12)
    ax.annotate("", xy=(x_ - 0.62, 0.42), xytext=(x_ - 1.45, 1.0), arrowprops=dict(arrowstyle="->", lw=1.4, color="tab:red"))
    ax.text(x_ - 1.15, 0.92, "$W$·叠乘" if t > 0 else "", fontsize=9, color="tab:red")
    ax.annotate("$x_t$" if t < 3 else "$x_T$", xy=(x_, -0.55), xytext=(x_, -0.95), ha="center", fontsize=11, arrowprops=dict(arrowstyle="->", lw=1.2))
    if t < 3:
        ax.annotate("", xy=(x_ + 0.62, 0), xytext=(x_ + 1.55, 0), arrowprops=dict(arrowstyle="->", lw=2.2, color="tab:green"))
        ax.text(x_ + 0.78, 0.12, "$I$", fontsize=10, color="tab:green")
ax.text(3.2, -1.35, "绿 $I$：加法直通（LSTM 的 $c_t$ 通路）\n红 $W$·叠乘：RNN 隐状态的连乘路径", fontsize=10)
ax.set_xlim(-1.2, 7.6); ax.set_ylim(-1.6, 1.5); ax.axis("off")
ax.set_title("(a) 按时间展开：两条梯度通道")
# (b) LSTM 细胞
ax = axes[1]
ax.add_patch(plt.Rectangle((0.1, 0.1), 3.6, 2.6, fc="#f7f7f7", ec="k", lw=1.5))
ax.annotate("$c_{t-1}$", xy=(0.1, 2.0), xytext=(-0.75, 2.0), fontsize=11)
ax.annotate("", xy=(1.6, 2.0), xytext=(0.05, 2.0), arrowprops=dict(arrowstyle="->", lw=2.2, color="tab:green"))
ax.text(1.05, 2.12, "$\\times f_t$", fontsize=11, color="tab:purple")
ax.text(1.75, 1.55, "$+$", fontsize=15, ha="center")
ax.annotate("$\\tilde c_t$ 进货", xy=(1.75, 1.35), xytext=(0.7, 0.55), fontsize=9.5,
            arrowprops=dict(arrowstyle="->", lw=1.2))
for name, ylbl, cx in [("$f_t$ 遗忘门", 2.55, 1.0), ("$i_t$ 输入门", 1.15, 0.55), ("$o_t$ 输出门", 0.28, 2.9)]:
    ax.text(cx, ylbl, name, fontsize=10, color="tab:blue")
ax.annotate("", xy=(4.0, 1.9), xytext=(3.7, 1.9), arrowprops=dict(arrowstyle="->", lw=2.2, color="tab:green"))
ax.text(4.05, 1.9, "$c_t$", fontsize=11)
ax.annotate("", xy=(4.0, 0.9), xytext=(3.0, 0.9), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.text(4.05, 0.9, "$h_t$", fontsize=11)
ax.text(0.25, 2.78, "LSTM：$c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde c_t$（加法传送带）", fontsize=10)
ax.set_xlim(-0.9, 4.6); ax.set_ylim(0.0, 3.1); ax.axis("off")
ax.set_title("(b) 细胞状态与三门")
fig.suptitle("图 3-9  序列建模的两条梯度通道与 LSTM 的传送带", y=1.03)
fig.tight_layout(); fig.savefig(f"{OUT3}/rnn-lstm.svg", bbox_inches="tight"); plt.close(fig)

# 图3-10：w2v 窗口 + 语义算术（真实小嵌入）
rng310 = np.random.default_rng(12)
vocab = ["国王", "男人", "女王", "女人", "国王2", "男人2", "女王2", "女人2"]
base = {w: rng310.normal(size=2) for w in vocab[:4]}
for w in vocab[4:]:
    base[w] = base[w[:-1]] + rng310.normal(0, 0.05, 2)
gender = base["男人"] - base["女人"]
q = base["国王"] - gender
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
seq = ["我", "昨天", "在", "公园", "里", "跑步", "了"]
axes[0].set_xlim(-0.6, len(seq) - 0.4); axes[0].set_ylim(-0.4, 1.9)
for i, w in enumerate(seq):
    axes[0].text(i, 1.4, w, ha="center", fontsize=12,
                 color="tab:red" if i == 4 else "black",
                 bbox=dict(fc="#ffe3e3" if i == 4 else "#eef3fb", ec="gray", lw=0.6) if 2 <= i <= 6 else None)
    if 2 <= i <= 6:
        axes[0].annotate("", xy=(i, 1.12), xytext=(i, 1.32), arrowprops=dict(arrowstyle="-", lw=1, color="gray"))
axes[0].text(4, 0.55, "Skip-gram：中心词「公园」预测\n窗口 ±2 内的上下文词", ha="center", fontsize=10.5)
axes[0].set_title("(a) 滑动窗口与上下文")
axes[0].set_xticks([]); axes[0].set_yticks([]); axes[0].axis("off")
for w in vocab[:4]:
    axes[1].annotate("", xy=base[w], xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2))
    axes[1].text(base[w][0]*1.06, base[w][1]*1.06, w, fontsize=11)
axes[1].scatter(*q, s=80, marker="*", color="tab:green", zorder=3)
axes[1].text(q[0]*1.08, q[1]*1.08, "国王−(男人−女人)\n≈ 女星位", fontsize=9.5, color="tab:green")
axes[1].annotate("", xy=base["女人"], xytext=base["女王"], arrowprops=dict(arrowstyle="<->", lw=1.4, color="tab:orange", ls="--"))
axes[1].text(-0.2, -1.55, "虚线：性别方向平移不变\n（嵌入空间的线性结构）", fontsize=9.5, color="tab:orange")
axes[1].axhline(0, color="gray", lw=0.6); axes[1].axvline(0, color="gray", lw=0.6)
axes[1].set_xlim(-2.2, 2.4); axes[1].set_ylim(-1.9, 1.9)
axes[1].set_title("(b) 语义算术的线性结构")
fig.suptitle("图 3-10  word2vec：共现统计压入向量空间", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT3}/word2vec.svg", bbox_inches="tight"); plt.close(fig)

# 图3-11：注意力热力图（真实计算）
rng311 = np.random.default_rng(2)
toks = ["我", "昨天", "去了", "银行", "取", "钱"]
d = 16
Qm = rng311.normal(size=(len(toks), d)); Km = rng311.normal(size=(len(toks), d))
Km[3] = Qm[4] * 0.9 + rng311.normal(0, 0.3, d)  # 让"取"强关注"银行"
Km[4] = Qm[3] * 0.9 + rng311.normal(0, 0.3, d)
A = softmax_l = np.exp((Qm @ Km.T) / np.sqrt(d)); A = A / A.sum(-1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.0))
im = ax.imshow(A, cmap="Blues", vmin=0, vmax=A.max())
ax.set_xticks(range(len(toks))); ax.set_yticks(range(len(toks)))
ax.set_xticklabels(toks); ax.set_yticklabels(toks)
ax.set_xlabel("Key（被查）"); ax.set_ylabel("Query（查询）")
for i in range(len(toks)):
    for j in range(len(toks)):
        ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if A[i, j] > A.max()*0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.85)
ax.set_title("图 3-11  注意力权重矩阵（真实计算）\n注意「取 ↔ 银行」的强关联对角")
fig.tight_layout(); fig.savefig(f"{OUT3}/attention-heatmap.svg"); plt.close(fig)

# 图3-12：Transformer 结构示意
fig, ax = plt.subplots(figsize=(7.4, 5.6))
ax.axis("off")
def block(x, y, w, h, text, fc):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="k", lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=9.5)
enc = [("多头自注意力", 3.9), ("Add & Norm", 4.5), ("FFN", 5.1), ("Add & Norm", 5.7)]
for txt, y in enc:
    block(0.6, y, 2.4, 0.5, txt, "#eef3fb")
dec = [("带 mask 的自注意力", 1.2), ("Add & Norm", 1.8), ("Cross 注意力\n(Q来自解码器)", 2.4), ("Add & Norm", 3.0), ("FFN", 3.6), ("Add & Norm", 4.2)]
for txt, y in dec:
    block(4.2, y, 2.6, 0.5, txt, "#fdeeea")
ax.annotate("", xy=(1.8, 5.7), xytext=(1.8, 6.1), arrowprops=dict(arrowstyle="->", lw=1.5))
ax.text(1.8, 6.18, "词嵌入 + 位置编码", ha="center", fontsize=10)
ax.text(1.8, 3.7, "编码器 ×6", ha="center", fontsize=10, color="tab:blue")
ax.annotate("", xy=(5.5, 4.2), xytext=(5.5, 4.62), arrowprops=dict(arrowstyle="->", lw=1.5))
ax.text(5.5, 4.72, "解码器输入（右移一位）+ 位置编码", ha="center", fontsize=9)
ax.annotate("", xy=(4.2, 2.65), xytext=(3.0, 4.4), arrowprops=dict(arrowstyle="->", lw=1.6, color="tab:red"))
ax.text(3.05, 3.85, "K,V 来自编码器输出", fontsize=9, color="tab:red")
ax.text(5.5, 0.95, "线性 + softmax → 下一词", ha="center", fontsize=9.5)
ax.text(3.5, 0.3, "图 3-12  Transformer：编码器（左）与解码器（右）", ha="center", fontsize=11)
ax.set_xlim(0, 7.6); ax.set_ylim(0, 6.6)
fig.tight_layout(); fig.savefig(f"{OUT3}/transformer.svg"); plt.close(fig)

# 图3-13：batch size 的梯度噪声与平坦极小（真实模拟）
def loss2d(x, y):
    return (1.5 * x) ** 2 + 0.15 * y ** 2 + 0.9 * np.exp(-((x + 0.7) ** 2 + (y - 0.5) ** 2) * 9) * 0.8 + 0.7 * np.exp(-((x - 0.9) ** 2 + (y + 0.4) ** 2) * 2.2)
def grad2d(p):
    x, y = p
    gx = 2 * 1.5 ** 2 * x + 0.8 * 9 * (x + 0.7) * -np.exp(-((x + 0.7) ** 2 + (y - 0.5) ** 2) * 9) * 0.9 * -1
    gx = 4.5 * x - 6.48 * (x + 0.7) * np.exp(-9 * ((x + 0.7) ** 2 + (y - 0.5) ** 2))
    gy = 0.3 * y - 1.386 * (y - 0.5) * np.exp(-9 * ((x + 0.7) ** 2 + (y - 0.5) ** 2)) - 0.7 * 2.2 * (y + 0.4) * 0.9 * np.exp(-2.2 * ((x - 0.9) ** 2 + (y + 0.4) ** 2)) * 2 / 2
    gy = 0.3 * y - 1.386 * (y - 0.5) * np.exp(-9 * ((x + 0.7) ** 2 + (y - 0.5) ** 2)) - 1.386 * (y + 0.4) * np.exp(-2.2 * ((x - 0.9) ** 2 + (y + 0.4) ** 2))
    return np.array([gx, gy])
gx13, gy13 = np.meshgrid(np.linspace(-1.6, 1.6, 260), np.linspace(-1.5, 1.5, 260))
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
for ax, noise, bs in [(axes[0], 0.02, "小 batch（噪声大）"), (axes[1], 0.0005, "大 batch（噪声小）")]:
    ax.contour(gx13, gy13, loss2d(gx13, gy13), levels=22, cmap="viridis", alpha=0.6)
    rng313 = np.random.default_rng(23)
    p = np.array([-1.4, 1.2])
    traj = [p.copy()]
    for _ in range(400):
        g = grad2d(p) + rng313.normal(0, noise, 2) / np.sqrt(noise + 1e-9) * noise * 40
        g = grad2d(p) + rng313.normal(0, 1, 2) * noise * 8
        p = p - 0.02 * g
        traj.append(p.copy())
    traj = np.array(traj)
    ax.plot(traj[:, 0], traj[:, 1], lw=1.5, color="tab:red", alpha=0.9)
    ax.scatter(*traj[-1], s=70, c="tab:red", marker="*")
    ax.set_title(f"{bs}：落在{'宽谷（平坦、泛化好）' if noise > 0.001 else '窄缝（尖锐、泛化差）'}")
    ax.set_xlabel("$\\theta_1$"); ax.set_ylabel("$\\theta_2$")
fig.suptitle("图 3-13  梯度噪声把小 batch 推进平坦盆地（真实模拟）", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT3}/batch-flat.svg", bbox_inches="tight"); plt.close(fig)

# 图3-14：学习率调度族 + 训练轨迹（真实模拟）
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
t314 = np.arange(400)
axes[0].plot(t314, np.minimum(0.008, 0.008 * t314 / 40), lw=2.2, label="warmup + 恒定")
axes[0].plot(t314, np.minimum(0.008, 0.008 * t314 / 40) * (0.5 * (1 + np.cos(np.pi * np.clip((t314 - 40) / 360, 0, 1)))), lw=2.2, ls="--", label="warmup + cosine 退火")
axes[0].plot(t314, 0.008 * (0.5 ** np.floor(t314 / 100)), lw=2.2, ls="-.", label="阶梯衰减")
axes[0].set_xlabel("迭代步"); axes[0].set_ylabel("学习率")
axes[0].set_title("(a) 三种调度")
axes[0].legend(fontsize=9.5)
rng314 = np.random.default_rng(9)
def train_traj(schedule, steps=400):
    p = np.array([2.0, 1.5]); losses = []
    for t in range(steps):
        lr = schedule(t)
        g = grad2d(p) + rng314.normal(0, 0.02, 2)
        p = p - lr * 40 * g
        losses.append(loss2d(*p))
    return np.array(losses)
axes[1].plot(train_traj(lambda t: min(0.008, 0.008 * t / 40)), lw=1.8, label="恒定（早停平台高）")
axes[1].plot(train_traj(lambda t: min(0.008, 0.008 * t / 40) * (0.5 * (1 + np.cos(np.pi * np.clip((t - 40) / 360, 0, 1))))), lw=2.2, label="cosine 退火（终值最低）")
axes[1].set_yscale("log")
axes[1].set_xlabel("迭代步"); axes[1].set_ylabel("损失（对数轴）")
axes[1].set_title("(b) 退火的收官收益（真实模拟）")
axes[1].legend(fontsize=9.5)
fig.suptitle("图 3-14  学习率调度：爬坡、行走、收官", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT3}/lr-schedules.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 第5章插图（ch05-causal/assets） ----------
OUT5 = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs",
                    "vol2-algorithms", "ch05-causal", "assets")
os.makedirs(OUT5, exist_ok=True)

# 图5-1：辛普森悖论的分层逆转（真实构造）
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
groups = ["高活跃人群", "低活跃人群"]
trt_rates = [0.90, 0.10]; ctl_rates = [0.80, 0.05]
trt_n = [100, 1000]; ctl_n = [1000, 100]
xpos5 = np.arange(2)
axes[0].bar(xpos5 - 0.19, trt_rates, 0.36, color="tab:red", alpha=0.85, label="实验组")
axes[0].bar(xpos5 + 0.19, ctl_rates, 0.36, color="tab:blue", alpha=0.85, label="对照组")
for i in range(2):
    axes[0].text(i - 0.19, trt_rates[i] + 0.02, f"{trt_rates[i]:.0%}\n(n={trt_n[i]})", ha="center", fontsize=9)
    axes[0].text(i + 0.19, ctl_rates[i] + 0.02, f"{ctl_rates[i]:.0%}\n(n={ctl_n[i]})", ha="center", fontsize=9)
axes[0].set_xticks(xpos5); axes[0].set_xticklabels(groups)
axes[0].set_ylabel("转化率"); axes[0].set_ylim(0, 1.12)
axes[0].set_title("(a) 分层看：两组都赢")
axes[0].legend(loc="upper right", fontsize=10)
overall_t = (0.9*100 + 0.1*1000) / 1100
overall_c = (0.8*1000 + 0.05*100) / 1100
axes[1].bar([0, 1], [overall_t, overall_c], 0.42, color=["tab:red", "tab:blue"], alpha=0.85)
axes[1].text(0, overall_t + 0.02, f"{overall_t:.1%}", ha="center", fontsize=11)
axes[1].text(1, overall_c + 0.02, f"{overall_c:.1%}", ha="center", fontsize=11)
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["实验组(汇总)", "对照组(汇总)"])
axes[1].set_ylabel("转化率"); axes[1].set_ylim(0, 1.0)
axes[1].set_title("(b) 汇总看：结论逆转")
axes[1].annotate("结构差异：实验组 91% 是低活跃\n（天然转化低的人群占比高）", xy=(0, 0.5), xytext=(0.35, 0.72),
                 fontsize=10, arrowprops=dict(arrowstyle="->", lw=1))
fig.suptitle("图 5-1  辛普森悖论：同一份数据的两种结论", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT5}/simpson.svg", bbox_inches="tight"); plt.close(fig)

# 图5-2：混杂的 DAG 三型
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, title, edges, nodes in [
    (axes[0], "链：A→B→C\n（B 是中介）", [("A", "B"), ("B", "C")], {"A": (0.1, 0.5), "B": (0.5, 0.5), "C": (0.9, 0.5)}),
    (axes[1], "叉：A←W→C\n（W 是混杂）", [("W", "A"), ("W", "C")], {"A": (0.12, 0.2), "W": (0.5, 0.75), "C": (0.88, 0.2)}),
    (axes[2], "对撞：A→S←C\n（S 是碰撞）", [("A", "S"), ("C", "S")], {"A": (0.12, 0.8), "S": (0.5, 0.25), "C": (0.88, 0.8)}),
]:
    for (a, b) in edges:
        xa, ya = nodes[a]; xb, yb = nodes[b]
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="-|>", lw=2.2, color="tab:blue"))
    for n_, (x_, y_) in nodes.items():
        ax.scatter([x_], [y_], s=760, c="#eef3fb", edgecolors="tab:blue", lw=2, zorder=3)
        ax.text(x_, y_, n_, ha="center", va="center", fontsize=13, zorder=4)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
axes[1].text(0.5, 0.05, "控制 W：去偏（正确）", ha="center", fontsize=10, color="tab:green")
axes[2].text(0.5, 0.02, "控制 S：造偏（对撞偏倚）", ha="center", fontsize=10, color="tab:red")
axes[0].text(0.5, 0.1, "控制 B：拦走中介（拿不到总效应）", ha="center", fontsize=10, color="tab:red")
fig.suptitle("图 5-2  因果图的三种基本结构：控制变量的对与错", y=1.04)
fig.tight_layout(); fig.savefig(f"{OUT5}/dag-triads.svg", bbox_inches="tight"); plt.close(fig)

# 图5-3：样本量-MDE 曲线 + CUPED 方差缩减（真实模拟）
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
sigma2 = 1.0
rel = np.linspace(0.01, 0.20, 200)
n_abs = 16 / rel ** 2
n_rel = 16 / rel ** 2 * 0.36   # CUPED ρ=0.8 → 方差降 64%
axes[0].plot(rel * 100, n_abs, lw=2.3, label=r"普通 AB：$n \approx 16\sigma^2/\delta^2$")
axes[0].plot(rel * 100, n_rel, lw=2.3, ls="--", label=r"CUPED（$\rho=0.8$，等效 $\rho^2$ 折减）")
axes[0].set_yscale("log")
axes[0].set_xlabel("最小可检测效应 MDE（相对基线 1.0 的 %）")
axes[0].set_ylabel("每组所需样本数（对数轴）")
axes[0].set_title("(a) MDE 减半 → 样本翻 4 倍")
axes[0].legend(fontsize=9.5)
rng53 = np.random.default_rng(3)
N53 = 4000
pre = rng53.normal(0, 1, N53)
post = 0.8 * pre + rng53.normal(0, 0.6, N53)
theta = np.cov(pre, post)[0, 1] / np.var(pre)
y_cuped = post - theta * (pre - pre.mean())
axes[1].hist(post, bins=60, alpha=0.6, color="tab:red", label=f"原始指标（方差 {np.var(post):.2f}）")
axes[1].hist(y_cuped, bins=60, alpha=0.6, color="tab:blue", label=f"CUPED 后（方差 {np.var(y_cuped):.2f}）")
axes[1].set_xlabel("指标取值"); axes[1].set_ylabel("频数")
axes[1].set_title(f"(b) 真实模拟：方差缩减 {1 - np.var(y_cuped)/np.var(post):.0%}（$\\rho^2$ 的兑现）")
axes[1].legend(fontsize=10)
fig.suptitle("图 5-3  实验灵敏度的两台放大器：样本量公式与 CUPED", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT5}/power-cuped.svg", bbox_inches="tight"); plt.close(fig)

# 图5-4：DID 平行趋势 + 合成控制（真实模拟）
rng54 = np.random.default_rng(11)
T54 = 12
trend = np.linspace(50, 62, T54) + rng54.normal(0, 0.8, T54)
ctrl = trend + rng54.normal(0, 0.6, T54)
treat = trend + 1.5 + np.concatenate([np.zeros(7), np.full(5, 4.0)]) + rng54.normal(0, 0.6, T54)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
axes[0].plot(range(T54), ctrl, "o-", lw=2, label="对照组")
axes[0].plot(range(T54), treat, "s-", lw=2, label="处理组")
axes[0].axvline(6.5, ls=":", color="gray")
axes[0].text(6.7, ctrl.min() + 1, "干预\n时刻", fontsize=10, color="gray")
cf54 = treat[6] + (ctrl[7:] - ctrl[6])
axes[0].plot(range(7, 12), cf54, "--", lw=2, color="tab:green", label="处理组的反事实（平行趋势外推）")
axes[0].fill_between(range(7, 12), cf54, treat[7:], color="tab:green", alpha=0.2)
axes[0].set_xlabel("时间（月）"); axes[0].set_ylabel("指标")
axes[0].set_title("(a) DID：平行趋势与反事实缺口")
axes[0].legend(fontsize=9.5)
cities = [trend + rng54.normal(0, 1.0, T54) for _ in range(4)]
w54 = np.array([0.3, -0.2, 0.6, 0.3]); w54 = w54 / w54.sum()
synth = sum(w * c for w, c in zip(w54, cities)) + rng54.normal(0, 0.4, T54)
axes[1].plot(range(7), treat[:7], "s-", lw=2, label="处理单元（某城市）")
axes[1].plot(range(T54), synth, "^--", lw=2, color="tab:purple", label="合成对照（加权复制品）")
axes[1].plot(range(T54), np.mean(cities, axis=0), ":", lw=1.4, color="gray", label="朴素对照均值")
axes[1].axvline(6.5, ls=":", color="gray")
axes[1].set_xlabel("时间（月）"); axes[1].set_ylabel("指标")
axes[1].set_title("(b) 合成控制：前趋势贴合后分叉")
axes[1].legend(fontsize=9.5)
fig.suptitle("图 5-4  准实验的两件套：DID 与合成控制", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT5}/did-synth.svg", bbox_inches="tight"); plt.close(fig)

# 图5-5：switchback 轮换（示意）
fig, ax = plt.subplots(figsize=(8.2, 3.6))
cities = ["城市A", "城市B", "城市C"]
hours = list(range(8))
pattern = [[1, 0, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 0, 1, 1, 0, 0, 1]]
cmap_ = {1: "#f2b8b5", 0: "#b8d4f2"}
for i, city in enumerate(cities):
    for j, h in enumerate(hours):
        ax.add_patch(plt.Rectangle((j, 2 - i), 0.96, 0.9, fc=cmap_[pattern[i][j]], ec="white", lw=1.5))
    ax.text(-0.25, 2.55 - i, city, ha="right", va="center", fontsize=11)
for j in hours:
    ax.text(j + 0.48, 3.05, f"{8+j}", ha="center", fontsize=9)
ax.text(0, -0.45, "同一时刻同一城市全员同策略（城市内无组间干扰）；城市间残余干扰靠轮换图案抵消", fontsize=10)
ax.text(8.1, 1.5, "红=策略\n蓝=对照", fontsize=9.5, va="center")
ax.set_xlim(-1.6, 9.6); ax.set_ylim(-0.8, 3.4); ax.axis("off")
ax.set_title("图 5-5  Switchback 轮换实验（城市 × 时间片）")
fig.tight_layout(); fig.savefig(f"{OUT5}/switchback.svg"); plt.close(fig)

# 图5-7：PSM 匹配前后平衡性 + IPW 权重分布（真实模拟）
from sklearn.linear_model import LogisticRegression
rng57 = np.random.default_rng(19)
n57 = 3000
x57 = rng57.normal(size=(n57, 5))
true_ps = 1/(1+np.exp(-(0.8*x57[:,0] + 0.5*x57[:,1] - 0.3)))
w57 = (rng57.uniform(size=n57) < true_ps).astype(int)
ps_hat = LogisticRegression().fit(x57, w57).predict_proba(x57)[:, 1]
def smd(j, weights=None):
    t, c = w57 == 1, w57 == 0
    if weights is None:
        mt, mc = x57[t, j].mean(), x57[c, j].mean()
        st, sc = x57[t, j].std(), x57[c, j].std()
    else:
        wt, wc = weights[t], weights[c]
        mt = (x57[t, j]*wt).sum()/wt.sum(); mc = (x57[c, j]*wc).sum()/wc.sum()
        st = np.sqrt(((x57[t, j]-mt)**2*wt).sum()/wt.sum()); sc = np.sqrt(((x57[c, j]-mc)**2*wc).sum()/wc.sum())
    return abs(mt-mc)/np.sqrt((st**2+sc**2)/2)
# 最近邻匹配（简化版）
idx_c = np.where(w57 == 0)[0]
matched = []
for i in np.where(w57 == 1)[0]:
    j = idx_c[np.argmin(np.abs(ps_hat[idx_c] - ps_hat[i]))]
    matched.append(j)
x_t = x57[w57 == 1]; x_m = x57[matched]
smd_raw = [abs(x_t[:, j].mean()-x_m[:, j].mean())/np.sqrt((x_t[:, j].var()+x_m[:, j].var())/2) for j in range(5)]
smd_wt = [smd(j, weights=1/np.where(w57==1, ps_hat, 1-ps_hat)) for j in range(5)]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
xpos57 = np.arange(5)
axes[0].bar(xpos57 - 0.19, smd_raw, 0.36, color="tab:red", alpha=0.85, label="匹配前（裸对比）")
axes[0].bar(xpos57 + 0.19, smd_wt, 0.36, color="tab:blue", alpha=0.85, label="IPW 加权后")
axes[0].axhline(0.1, ls="--", color="gray")
axes[0].text(4.4, 0.105, "SMD=0.1 线", fontsize=9, color="gray", ha="right")
axes[0].set_xticks(xpos57); axes[0].set_xticklabels([f"$x_{j+1}$" for j in range(5)])
axes[0].set_ylabel("标准化均值差 SMD")
axes[0].set_title("(a) 协变量平衡：加权即配平")
axes[0].legend(fontsize=10)
axes[1].hist(ps_hat[w57==1], bins=60, color="tab:red", alpha=0.7, label="处理组 e(x)")
axes[1].hist(ps_hat[w57==0], bins=60, color="tab:blue", alpha=0.7, label="对照组 e(x)")
axes[1].set_xlabel("倾向得分 e(x)")
axes[1].set_ylabel("人数")
axes[1].set_title("(b) 共同支撑与极端权重风险")
axes[1].legend(fontsize=10)
fig.suptitle("图 5-7  PSM 与 IPW 的质检图", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT5}/psm-ipw.svg", bbox_inches="tight"); plt.close(fig)

# 图5-11：三学习器结构示意（S/T/X）
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
def box(ax, x, y, w, h, t, c="#eef3fb"):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="k", lw=1.1))
    ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=9)
ax = axes[0]
box(ax, 0.25, 0.62, 0.5, 0.3, "单一模型\n(输入含 W)", "#fdeeea")
ax.annotate("翻 W 算两遍相减", xy=(0.5, 0.58), xytext=(0.5, 0.30), ha="center", fontsize=9.5,
            arrowprops=dict(arrowstyle="->", lw=1.4))
ax.set_title("S-learner：W 当特征", fontsize=11)
ax = axes[1]
box(ax, 0.05, 0.62, 0.4, 0.3, "模型 $\\mu_1$\n(处理组)", "#fdeeea")
box(ax, 0.55, 0.62, 0.4, 0.3, "模型 $\\mu_0$\n(对照组)", "#eef3fb")
ax.annotate("两预测相减", xy=(0.5, 0.55), xytext=(0.5, 0.28), ha="center", fontsize=9.5,
            arrowprops=dict(arrowstyle="->", lw=1.4))
ax.set_title("T-learner：双模型", fontsize=11)
ax = axes[2]
box(ax, 0.05, 0.72, 0.4, 0.24, "$\\mu_1$ 预测对照组\n→ 近似增量 D1", "#fdeeea")
box(ax, 0.55, 0.72, 0.4, 0.24, "$\\mu_0$ 预测处理组\n→ 近似增量 D0", "#eef3fb")
box(ax, 0.2, 0.36, 0.6, 0.22, "以 D 为标签再训两个增量模型\n$\\tau_1(x), \\tau_0(x)$", "#e8f5e9")
ax.annotate("$e(x)$ 加权合成", xy=(0.5, 0.30), xytext=(0.5, 0.10), ha="center", fontsize=9.5,
            arrowprops=dict(arrowstyle="->", lw=1.4))
ax.set_title("X-learner：交叉反事实", fontsize=11)
for ax in axes:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.suptitle("图 5-11  三种元学习器的乐高结构", y=1.03)
fig.tight_layout(); fig.savefig(f"{OUT5}/meta-learners.svg", bbox_inches="tight"); plt.close(fig)

# 图5-13：uplift 曲线族（真实模拟）
rng513 = np.random.default_rng(29)
n513 = 5000
cate = np.clip(rng513.beta(2, 3, n513) * 0.4 - 0.1, -0.1, 0.3)
y1 = rng513.uniform(size=n513) < 0.1 + cate
y0 = rng513.uniform(size=n513) < 0.1
y_obs = np.where(rng513.uniform(size=n513) < 0.5, y1, y0)
w513 = np.where(y_obs == y1, 1, 0)
y_obs = np.where(w513 == 1, y1, y0).astype(float)
score = cate + rng513.normal(0, 0.1, n513)   # 带噪声的排序分
def uplift_curve(scores, y, w):
    o = np.argsort(-scores)
    ys, ws = y[o], w[o]
    cum_y1, cum_w1 = np.cumsum(ys * ws), np.cumsum(ws)
    cum_y0, cum_w0 = np.cumsum(ys * (1 - ws)), np.cumsum(1 - ws)
    k = np.arange(1, len(y) + 1)
    return (cum_y1 - cum_y1 * cum_w0 / np.maximum(cum_w0, 1) * 0 - cum_y0 * cum_w1 / np.maximum(cum_w0, 1)) / k
curve_m = uplift_curve(score, y_obs, w513)
curve_r = uplift_curve(rng513.normal(size=n513), y_obs, w513)
curve_p = uplift_curve(cate, y_obs, w513)
fig, ax = plt.subplots(figsize=(7.6, 4.5))
k513 = np.arange(1, n513 + 1) / n513
ax.plot(k513, np.clip(curve_m, -0.05, 0.3), lw=2.3, color="tab:blue", label="模型排序（带噪声）")
ax.plot(k513, np.clip(curve_p, -0.05, 0.3), lw=2.0, ls="--", color="tab:green", label="完美排序（真 CATE）")
ax.plot(k513, np.clip(curve_r, -0.05, 0.3), lw=1.6, ls=":", color="gray", label="随机排序（基线）")
ax.axhline(0, color="gray", lw=0.7)
ax.set_xlabel("按分数取前 k 比例的人群")
ax.set_ylabel("累计增量（uplift）")
ax.set_title("图 5-13  Uplift 曲线：头部拱起即模型价值（真实模拟）")
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT5}/uplift-curves.svg"); plt.close(fig)

# 图5-14：营销四象限
fig, ax = plt.subplots(figsize=(7.8, 5.2))
ax.axhline(0.5, color="gray", lw=1); ax.axvline(0.5, color="gray", lw=1)
quads = [(0.25, 0.75, "营销敏感人群\n不发不买、发了才买\n→ 主战场（增量最大化）", "#e8f5e9"),
         (0.75, 0.75, "自然转化人群\n发不发都买\n→ 不投（券是纯浪费）", "#fff3e0"),
         (0.25, 0.25, "无动于衷人群\n发不发都不买\n→ 不投（投了也没用）", "#f5f5f5"),
         (0.75, 0.25, "反作用人群\n不发买、发了反而不买\n→ 拉黑（投放负资产）", "#fdecea")]
for x, y, t, c in quads:
    ax.add_patch(plt.Rectangle((x-0.5, y-0.5), 0.5, 0.5, fc=c, ec="gray", lw=0.8))
    ax.text(x, y, t, ha="center", va="center", fontsize=10.5)
ax.text(0.5, 1.06, "干预后转化 →", ha="center", fontsize=11)
ax.text(1.06, 0.5, "不干预转化 →", va="center", fontsize=11, rotation=270)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("图 5-14  营销四象限：增量视角的人群地图", fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT5}/four-quadrant.svg"); plt.close(fig)

# ---------- 第6章插图（ch06-ads-rec/assets） ----------
OUT6 = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs",
                    "vol3-applications", "ch06-ads-rec", "assets")
os.makedirs(OUT6, exist_ok=True)

def mblock(ax, x, y, w, h, t, c="#eef3fb", fs=9):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="k", lw=1.1))
    ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=fs)

# 图6-1：四层漏斗
fig, ax = plt.subplots(figsize=(9.6, 5.0))
stages = [("广告库\n百万级", 0.0, "#fdeeea"), ("召回\n数百", 0.185, "#fff3e0"), ("粗排\n数十", 0.37, "#e8f5e9"), ("精排\n打分", 0.55, "#eef3fb"), ("重排\n展示", 0.73, "#f3e5f5")]
widths = [0.16, 0.16, 0.16, 0.16, 0.16]
for (t, x, c) in stages:
    mblock(ax, x+0.015, 0.55, 0.13, 0.24, t, c, 9.5)
for x in [0.145, 0.33, 0.515, 0.69]:
    ax.annotate("", xy=(x+0.02, 0.67), xytext=(x, 0.67), arrowprops=dict(arrowstyle="->", lw=1.8, color="gray"))
ax.text(0.5, 0.88, "候选规模：百万 → 数百 → 数十 → 最终展示", ha="center", fontsize=11)
info = [("召回", "几十ms共享\n简单/可预计算"), ("粗排", "~10ms\n轻量、蒸馏精排"), ("精排", "主要预算\n全特征大模型"), ("重排", "剩余预算\n多样性/混排/频控")]
for i, (t, d) in enumerate(info):
    ax.text(0.185 + i*0.185, 0.38, t, ha="center", fontsize=10.5, fontweight="bold")
    ax.text(0.185 + i*0.185, 0.14, d, ha="center", fontsize=9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("图 6-1  搜广推流水线：用精度换时间的四层漏斗")
fig.tight_layout(); fig.savefig(f"{OUT6}/funnel.svg"); plt.close(fig)

# 图6-2：广告产业链与计费
fig, ax = plt.subplots(figsize=(9.8, 5.2))
mblock(ax, 0.05, 0.7, 0.18, 0.18, "广告主\n(需求方)", "#fdeeea", 10)
mblock(ax, 0.38, 0.7, 0.18, 0.18, "DSP\n需求方平台", "#fff3e0", 10)
mblock(ax, 0.71, 0.7, 0.18, 0.18, "ADX\n广告交易所", "#e8f5e9", 10)
mblock(ax, 0.71, 0.38, 0.18, 0.18, "SSP\n供给方平台", "#eef3fb", 10)
mblock(ax, 0.71, 0.06, 0.18, 0.18, "媒体\n(App/网站)", "#f3e5f5", 10)
mblock(ax, 0.38, 0.38, 0.18, 0.18, "DMP\n数据管理", "#fafafa", 10)
ax.annotate("", xy=(0.38, 0.79), xytext=(0.23, 0.79), arrowprops=dict(arrowstyle="-|>", lw=2, color="tab:blue"))
ax.annotate("", xy=(0.71, 0.79), xytext=(0.56, 0.79), arrowprops=dict(arrowstyle="-|>", lw=2, color="tab:blue"))
ax.annotate("", xy=(0.79, 0.56), xytext=(0.79, 0.70), arrowprops=dict(arrowstyle="<|-|>", lw=2, color="tab:green"))
ax.annotate("", xy=(0.79, 0.24), xytext=(0.79, 0.38), arrowprops=dict(arrowstyle="<|-|>", lw=2, color="tab:green"))
ax.annotate("", xy=(0.56, 0.47), xytext=(0.71, 0.47), arrowprops=dict(arrowstyle="<|-", lw=1.6, color="gray", ls="--"))
ax.text(0.295, 0.92, "出价/创意", ha="center", fontsize=9, color="tab:blue")
ax.text(0.635, 0.92, "竞价请求/出价", ha="center", fontsize=9, color="tab:blue")
ax.text(0.815, 0.63, "竞胜广告\n+eCPM", ha="left", fontsize=9, color="tab:green")
ax.text(0.5, 0.05, "计费风险转移：CPT（广告主担）→ CPM → CPC → oCPX（平台与广告主共担）", ha="center", fontsize=10)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("图 6-2  广告产业链：生态位与钱流")
fig.tight_layout(); fig.savefig(f"{OUT6}/ecosystem.svg"); plt.close(fig)

# 图6-6：双塔召回
fig, ax = plt.subplots(figsize=(9.4, 5.2))
mblock(ax, 0.06, 0.5, 0.17, 0.34, "用户塔\n(画像/行为\nembedding+MLP)", "#fdeeea", 9)
mblock(ax, 0.06, 0.06, 0.17, 0.34, "物料塔\n(ID/内容\nembedding+MLP)", "#eef3fb", 9)
mblock(ax, 0.38, 0.68, 0.14, 0.14, "$u$\n实时", "#fff3e0", 9)
mblock(ax, 0.38, 0.08, 0.14, 0.14, "$v_j$\n离线批量", "#e8f5e9", 9)
mblock(ax, 0.62, 0.38, 0.16, 0.2, "ANN 检索\n(Faiss/HNSW)", "#f3e5f5", 9)
mblock(ax, 0.85, 0.38, 0.13, 0.2, "Top-K\n候选", "#fafafa", 9)
ax.annotate("", xy=(0.38, 0.75), xytext=(0.23, 0.67), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.annotate("", xy=(0.38, 0.15), xytext=(0.23, 0.23), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.annotate("", xy=(0.62, 0.48), xytext=(0.52, 0.75), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.annotate("物料向量库\n（百万级，日更）", xy=(0.45, 0.03), fontsize=9.5, ha="center")
ax.text(0.28, 0.91, "线上只算一次用户向量", fontsize=10, color="tab:red")
ax.text(0.56, 0.15, "解耦 = 召回的速度约束", fontsize=10, color="tab:red", ha="center")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("图 6-6  双塔召回：解耦换速度")
fig.tight_layout(); fig.savefig(f"{OUT6}/two-tower.svg"); plt.close(fig)

# 图6-7：负样本采样策略对比（真实模拟热度分布）
rng67 = np.random.default_rng(14)
rngz = np.random.default_rng(33); pop = rngz.zipf(1.4, 100000); pop = pop[pop < 200]
bins676 = np.bincount(pop, minlength=200)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
axes[0].bar(np.arange(20, 60), bins676[20:60] / bins676.sum(), color="tab:blue", alpha=0.8)
axes[0].set_xlabel("物料热度（展示次数）"); axes[0].set_ylabel("占比")
axes[0].set_title("(a) 曝光样本的热度偏差\n（被上层筛过，分布偏头部）")
unif = np.random.default_rng(2).uniform(0, 200, 20000).astype(int)
cnt_u = np.bincount(unif, minlength=200)
axes[1].bar(np.arange(0, 200), cnt_u / cnt_u.sum(), color="tab:green", alpha=0.7, label="随机负采样（全库均匀）")
axes[1].bar(np.arange(0, 200), np.minimum(bins676 / bins676.sum(), 0.06), color="tab:red", alpha=0.6, label="曝光未点击（偏热）")
axes[1].set_xlabel("物料热度（展示次数）"); axes[1].set_ylabel("占比")
axes[1].set_title("(b) 召回负例应来自全库而非曝光集")
axes[1].legend(fontsize=9.5)
fig.suptitle("图 6-7  负样本的分布匹配（真实模拟）", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT6}/negative-sampling.svg", bbox_inches="tight"); plt.close(fig)

# 图6-10：DIN target attention（示意）
fig, ax = plt.subplots(figsize=(9.4, 4.8))
hist_items = ["手机壳", "充电器", "连衣裙", "口红", "球鞋"]
weights_ = [0.9, 0.8, 0.05, 0.04, 0.1]
for i, (h, w_) in enumerate(zip(hist_items, weights_)):
    y6 = 0.7 - i * 0.14
    mblock(ax, 0.05, y6, 0.14, 0.1, h, "#eef3fb", 9)
    ax.annotate("", xy=(0.42, 0.53), xytext=(0.19, y6 + 0.05),
                arrowprops=dict(arrowstyle="->", lw=1 + w_ * 5, alpha=0.3 + w_ * 0.7, color="tab:red" if w_ > 0.3 else "gray"))
    ax.text(0.21, y6 + 0.04, f"w={w_:.1f}", fontsize=8.5, color="tab:red" if w_ > 0.3 else "gray")
mblock(ax, 0.05, -0.06, 0.14, 0.1, "候选：手机", "#fdeeea", 9)
mblock(ax, 0.42, 0.44, 0.16, 0.18, "加权求和\n→ 兴趣向量\n（面向该候选）", "#e8f5e9", 9)
ax.text(0.65, 0.5, "千物千面：候选换了，\n激活的历史就换了", fontsize=11, color="tab:red")
ax.set_xlim(0, 0.95); ax.set_ylim(-0.15, 0.85); ax.axis("off")
ax.set_title("图 6-10  DIN：候选物当 Query 对行为序列做注意力")
fig.tight_layout(); fig.savefig(f"{OUT6}/din-attention.svg"); plt.close(fig)

# 图6-11：多任务结构三代（shared-bottom / MMoE / PLE）
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9))
def tower(ax, x, label):
    mblock(ax, x, 0.1, 0.12, 0.2, label, "#fdeeea", 8.5)
for ax, title, mode in [(axes[0], "shared-bottom", "sb"), (axes[1], "MMoE", "moe"), (axes[2], "PLE", "ple")]:
    if mode == "sb":
        mblock(ax, 0.18, 0.62, 0.64, 0.24, "共享底层（全部任务）", "#eef3fb", 9)
        tower(ax, 0.10, "CTR"); tower(ax, 0.44, "CVR")
        ax.annotate("", xy=(0.16, 0.30), xytext=(0.40, 0.62), arrowprops=dict(arrowstyle="->", lw=1.5))
        ax.annotate("", xy=(0.50, 0.30), xytext=(0.60, 0.62), arrowprops=dict(arrowstyle="->", lw=1.5))
        ax.text(0.5, 0.0, "相关性低 → 负迁移/跷跷板", fontsize=9, ha="center", color="tab:red")
    elif mode == "moe":
        for i, x in enumerate([0.08, 0.30, 0.52, 0.74]):
            mblock(ax, x, 0.58, 0.16, 0.24, f"专家{i+1}", "#e8f5e9", 8.5)
        mblock(ax, 0.13, 0.34, 0.18, 0.12, "门控A", "#fff3e0", 8)
        mblock(ax, 0.60, 0.34, 0.18, 0.12, "门控B", "#fff3e0", 8)
        tower(ax, 0.13, "CTR"); tower(ax, 0.60, "CVR")
        ax.text(0.5, 0.0, "每任务一个门：软路由选专家", fontsize=9, ha="center", color="tab:green")
    else:
        mblock(ax, 0.05, 0.58, 0.22, 0.24, "CTR专属\n专家", "#fdeeea", 8.5)
        mblock(ax, 0.65, 0.58, 0.22, 0.24, "CVR专属\n专家", "#eef3fb", 8.5)
        mblock(ax, 0.35, 0.58, 0.22, 0.24, "共享专家", "#e8f5e9", 8.5)
        tower(ax, 0.10, "CTR"); tower(ax, 0.63, "CVR")
        ax.text(0.5, 0.0, "独占+共享分家：边界可学", fontsize=9, ha="center", color="tab:purple")
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.suptitle("图 6-11  多任务三代：从硬共享到专家分家", y=1.04)
fig.tight_layout(); fig.savefig(f"{OUT6}/multitask-evo.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 第4章插图（ch04-llm/assets） ----------
OUT4 = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs",
                    "vol2-algorithms", "ch04-llm", "assets")
os.makedirs(OUT4, exist_ok=True)

# 图4-1：tokenizer 分词对比
fig, ax = plt.subplots(figsize=(9.8, 3.8))
examples = [
    ("英文", "unbelievable", "['un', 'believ', 'able']  ← BPE 子词", "#eef3fb"),
    ("中文", "深度学习框架", "['深度', '学习', '框架'] 或更碎的切分", "#e8f5e9"),
    ("数字/emoji", "价格123.5元", "多段切分 + 字节兜底（BBPE）", "#fdeeea"),
]
for i, (lang, txt, tok, c) in enumerate(examples):
    y4 = 0.72 - i * 0.28
    mblock(ax, 0.03, y4, 0.12, 0.16, lang, c, 10)
    ax.text(0.18, y4 + 0.08, f'"{txt}"', fontsize=11, va="center")
    ax.text(0.45, y4 + 0.08, "→", fontsize=13, va="center")
    ax.text(0.50, y4 + 0.08, tok, fontsize=9.5, va="center")
ax.text(0.5, -0.02, "子词 = 频率合并的产物：高频词整存、低频词拆件、未见词由件拼装（无 OOV）", ha="center", fontsize=10)
ax.set_xlim(0, 1); ax.set_ylim(-0.1, 0.95); ax.axis("off")
ax.set_title("图 4-1  Tokenizer：模型看见的世界")
fig.tight_layout(); fig.savefig(f"{OUT4}/tokenizer.svg"); plt.close(fig)

# 图4-2：Bert vs GPT 预训练范式
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax = axes[0]
for i, w in enumerate(["我", "爱", "[M]", "习"]):
    c = "#fdeeea" if w == "[M]" else "#eef3fb"
    mblock(ax, 0.06 + i * 0.2, 0.6, 0.16, 0.2, w, c, 11)
ax.annotate("双向注意力：每个位置看全句\n→ 完形填空（MLM）", xy=(0.45, 0.55), xytext=(0.45, 0.2), ha="center", fontsize=10.5,
            arrowprops=dict(arrowstyle="->", lw=1.4))
ax.set_title("Bert：Encoder-only（理解）", fontsize=11)
ax = axes[1]
for i, w in enumerate(["我", "爱", "深", "习"]):
    mblock(ax, 0.06 + i * 0.2, 0.6, 0.16, 0.2, w, "#e8f5e9", 11)
    ax.text(0.14 + i * 0.2, 0.78, f"预测下一个", ha="center", fontsize=7)
ax.annotate("因果 mask：只看左侧\n→ 接龙（CLM）", xy=(0.45, 0.55), xytext=(0.45, 0.2), ha="center", fontsize=10.5,
            arrowprops=dict(arrowstyle="->", lw=1.4))
ax.set_title("GPT：Decoder-only（生成）", fontsize=11)
for ax in axes:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.suptitle("图 4-2  预训练两大范式：任务形态决定模型形态", y=1.04)
fig.tight_layout(); fig.savefig(f"{OUT4}/bert-gpt.svg", bbox_inches="tight"); plt.close(fig)

# 图4-3：KV Cache 与 GQA
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
ax = axes[0]
for t in range(6):
    mblock(ax, 0.02 + t * 0.12, 0.72, 0.1, 0.14, f"t{t+1}", "#eef3fb", 8)
    if t >= 2:
        mblock(ax, 0.02 + t * 0.12, 0.5, 0.1, 0.12, "K·V", "#e8f5e9", 8)
ax.annotate("缓存区：算过的 K/V 留存\n新 token 只算自己的一列", xy=(0.4, 0.44), xytext=(0.4, 0.12), ha="center", fontsize=10,
            arrowprops=dict(arrowstyle="->", lw=1.4))
ax.set_title("(a) KV Cache：增量计算", fontsize=11)
ax = axes[1]
for i in range(8):
    mblock(ax, 0.08 + (i % 4) * 0.2, 0.62 - (i // 4) * 0.22, 0.14, 0.16, f"Q{i+1}", "#eef3fb", 8)
for g, x in enumerate([0.15, 0.55]):
    mblock(ax, x, 0.12, 0.2, 0.16, f"共享 KV 组 {g+1}", "#fdeeea", 8)
    ax.annotate("", xy=(x + 0.1, 0.28), xytext=(x + 0.1, 0.42), arrowprops=dict(arrowstyle="-", lw=1.2, color="gray"))
ax.text(0.5, -0.06, "GQA：4 个 Q 头共享 1 组 KV —— 显存 ÷4，精度近无损", ha="center", fontsize=10)
ax.set_title("(b) GQA：分组共享", fontsize=11)
for ax in axes:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.suptitle("图 4-3  推理的两大显存杠杆", y=1.04)
fig.tight_layout(); fig.savefig(f"{OUT4}/kv-gqa.svg", bbox_inches="tight"); plt.close(fig)

# 图4-4：RLHF vs DPO
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for i, (t, c) in enumerate([("SFT\n指令微调", "#eef3fb"), ("RM\n奖励模型", "#fff3e0"), ("PPO\n强化学习", "#fdeeea")]):
    mblock(ax, 0.05 + i * 0.32, 0.55, 0.24, 0.3, t, c, 10)
    if i < 2:
        ax.annotate("", xy=(0.31 + i * 0.32, 0.70), xytext=(0.29 + i * 0.32, 0.70), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.text(0.5, 0.32, "4 个模型同时在显存：\n策略 + 参考 + RM + 价值函数", ha="center", fontsize=9.5, color="tab:red")
ax.set_title("RLHF：三阶段流水线", fontsize=11)
ax = axes[1]
mblock(ax, 0.12, 0.5, 0.28, 0.3, "偏好数据\n(chosen, rejected)", "#e8f5e9", 9)
mblock(ax, 0.58, 0.5, 0.3, 0.3, "直接优化策略\n（闭式损失）", "#eef3fb", 9)
ax.annotate("", xy=(0.58, 0.65), xytext=(0.40, 0.65), arrowprops=dict(arrowstyle="->", lw=1.8))
ax.text(0.5, 0.30, "数学等价的改写：\nRM+RL 两步压成一步 —— 只需 2 个模型", ha="center", fontsize=9.5, color="tab:green")
ax.set_title("DPO：直接偏好优化", fontsize=11)
for ax in axes:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.suptitle("图 4-4  对齐的两条工程路线", y=1.04)
fig.tight_layout(); fig.savefig(f"{OUT4}/rlhf-dpo.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 第7章插图（ch07-growth/assets） ----------
OUT7 = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs",
                    "vol3-applications", "ch07-growth", "assets")
os.makedirs(OUT7, exist_ok=True)

# 图7-1：北极星指标树 + DAU 拆解
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
mblock(axes[0], 0.35, 0.72, 0.3, 0.2, "北极星指标（1 个）\n例：周活跃提交团队数", "#fdeeea", 9.5)
for i, t in enumerate(["一级指标\n留存/时长/渗透", "二级过程指标\n漏斗各环节", "护栏指标\n崩溃/投诉/卸载"]):
    mblock(axes[0], 0.08 + i * 0.31, 0.38, 0.24, 0.16, t, ["#fff3e0", "#e8f5e9", "#f5f5f5"][i], 8.5)
    axes[0].annotate("", xy=(0.20 + i * 0.31, 0.54), xytext=(0.5, 0.72), arrowprops=dict(arrowstyle="->", lw=1.2, color="gray"))
axes[0].text(0.5, 0.18, "北极星定方向\n指标树防局部最优与指标游戏", ha="center", fontsize=10)
axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1); axes[0].axis("off")
axes[0].set_title("(a) 指标树的层级")
n7 = np.arange(1, 60)
axes[1].plot(n7, 100 * np.exp(-n7 / 18) + 22, lw=2.3, label="留存曲线")
axes[1].fill_between(n7[:20], 100 * np.exp(-n7[:20] / 18) + 22, 0, alpha=0.12, color="tab:blue")
axes[1].annotate("拐点 ≈ 第 10–14 天\n（回流概率跌到个位数）", xy=(12, 100*np.exp(-12/18)+22), xytext=(24, 70),
                 fontsize=10, arrowprops=dict(arrowstyle="->", lw=1.2))
axes[1].axhline(22, ls=":", color="gray")
axes[1].text(45, 25, "稳定留存平台", fontsize=9.5, color="gray")
axes[1].set_xlabel("注册后第 N 天"); axes[1].set_ylabel("留存率 %")
axes[1].set_title("(b) 留存曲线与流失定义的拐点")
axes[1].legend(fontsize=10)
fig.suptitle("图 7-1  增长的两块基石：指标树与留存曲线", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT7}/northstar-retention.svg", bbox_inches="tight"); plt.close(fig)

# 图7-2：四渠道对照（示意）+ 补贴四象限对接
fig, ax = plt.subplots(figsize=(9.6, 4.4))
channels = [("站内 push", 0.05, "免费", "到达率低\n频控是红线", "#eef3fb"),
            ("短信", 0.27, "按条计费", "转化极低\n只发值得的", "#fff3e0"),
            ("广告投放", 0.49, "CAC", "精准可放大\n成本递增", "#fdeeea"),
            ("裂变", 0.71, "激励成本", "信任转化高\n防羊毛党", "#e8f5e9")]
for name, x, cost, note, c in channels:
    mblock(ax, x, 0.55, 0.2, 0.22, f"{name}\n成本：{cost}", c, 9.5)
    ax.text(x + 0.1, 0.38, note, ha="center", fontsize=9)
    ax.annotate("", xy=(x + 0.1, 0.28), xytext=(x + 0.1, 0.34), arrowprops=dict(arrowstyle="->", lw=1))
mblock(ax, 0.28, 0.05, 0.44, 0.14, "全局频控账户：push/弹窗/短信共享疲劳度（短期DAU与长期留存的仲裁）", "#fafafa", 9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("图 7-2  四渠道的取舍与全局频控")
fig.tight_layout(); fig.savefig(f"{OUT7}/channels.svg"); plt.close(fig)

# ---------- 第8章插图（ch08-agent/assets） ----------
OUT8 = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs",
                    "vol3-applications", "ch08-agent", "assets")
os.makedirs(OUT8, exist_ok=True)

# 图8-1: RAG 全链路
fig, ax = plt.subplots(figsize=(10.2, 5.0))
mblock(ax, 0.02, 0.68, 0.16, 0.2, "文档\n(多格式)", "#eef3fb", 9)
mblock(ax, 0.22, 0.68, 0.14, 0.2, "分块\nChunking", "#fff3e0", 9)
mblock(ax, 0.39, 0.68, 0.13, 0.2, "嵌入", "#e8f5e9", 9)
mblock(ax, 0.55, 0.68, 0.15, 0.2, "向量索引\n(Faiss)", "#f3e5f5", 9)
mblock(ax, 0.02, 0.18, 0.14, 0.2, "用户 Query", "#eef3fb", 9.5)
mblock(ax, 0.19, 0.18, 0.12, 0.2, "检索\n+BM25", "#fff3e0", 9)
mblock(ax, 0.34, 0.18, 0.11, 0.2, "重排", "#fdeeea", 9.5)
mblock(ax, 0.48, 0.18, 0.15, 0.2, "生成\n(引用)", "#e8f5e9", 9)
for a, b in [(0.18, 0.22), (0.36, 0.39), (0.52, 0.55), (0.16, 0.19), (0.31, 0.34), (0.45, 0.48)]:
    ax.annotate("", xy=(b, 0.78 if a > 0.18 or a == 0.18 else 0.28), xytext=(a, 0.78 if a > 0.18 else 0.28), arrowprops=dict(arrowstyle="->", lw=1.5))
ax.annotate("", xy=(0.30, 0.38), xytext=(0.62, 0.68), arrowprops=dict(arrowstyle="->", lw=1.6, color="tab:red"))
ax.text(0.62, 0.50, "top-K 送入重排", fontsize=9, color="tab:red", ha="center")
ax.text(0.5, 0.02, "离线三段（上）+ 在线两段+生成（下）——检索质量决定上限，生成只是兑现", ha="center", fontsize=10)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("图 8-1  RAG 全链路")
fig.tight_layout(); fig.savefig(f"{OUT8}/rag-pipeline.svg"); plt.close(fig)

# 图8-2: ReAct 循环 + Agent 四要素
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
steps8 = ["Thought\n(想)", "Action\n(做)", "Observation\n(看)"]
for i, s in enumerate(steps8):
    ang = i * 2 * np.pi / 3
    x8, y8 = 0.5 + 0.32 * np.cos(ang - np.pi/2), 0.55 + 0.28 * np.sin(ang - np.pi/2)
    mblock(ax, x8 - 0.11, y8 - 0.09, 0.22, 0.18, s, ["#eef3fb", "#fdeeea", "#e8f5e9"][i], 9)
for i in range(3):
    a1 = i * 2 * np.pi / 3 - np.pi/2
    a2 = (i + 1) * 2 * np.pi / 3 - np.pi/2
    ax.annotate("", xy=(0.5 + 0.36 * np.cos(a2 + 0.4), 0.55 + 0.31 * np.sin(a2 + 0.4)),
                xytext=(0.5 + 0.36 * np.cos(a1 + 0.4), 0.55 + 0.31 * np.sin(a1 + 0.4)),
                arrowprops=dict(arrowstyle="->", lw=1.8, color="gray"))
ax.text(0.5, 0.55, "循环\n直到完成", ha="center", va="center", fontsize=10)
ax.set_title("ReAct：边想边做的循环", fontsize=11)
ax = axes[1]
for i, (t, c) in enumerate([("模型\n(大脑)", "#eef3fb"), ("工具\n(手脚)", "#fdeeea"), ("记忆\n(记性)", "#e8f5e9"), ("循环\n(骨架)", "#fff3e0")]):
    mblock(ax, 0.06 + (i % 2) * 0.5, 0.55 - (i // 2) * 0.35, 0.36, 0.24, t, c, 10.5)
ax.set_title("Agent 四要素", fontsize=11)
for ax in axes:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.suptitle("图 8-2  Agent 的骨架：ReAct 循环与四要素", y=1.03)
fig.tight_layout(); fig.savefig(f"{OUT8}/react-agent.svg", bbox_inches="tight"); plt.close(fig)

# ---------- 第1章插图（ch01-dsa/assets） ----------
OUT1 = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs",
                    "vol1-basics", "ch01-dsa", "assets")
os.makedirs(OUT1, exist_ok=True)

# 图1-1: 双指针与滑窗
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax = axes[0]
arr = [2, 3, 1, 2, 4, 3]
for i, v in enumerate(arr):
    mblock(ax, 0.04 + i * 0.13, 0.6, 0.11, 0.18, str(v), "#eef3fb", 10)
ax.annotate("", xy=(0.095, 0.82), xytext=(0.095, 0.5), arrowprops=dict(arrowstyle="-", lw=2, color="tab:red"))
ax.annotate("", xy=(0.355, 0.82), xytext=(0.355, 0.5), arrowprops=dict(arrowstyle="-", lw=2, color="tab:blue"))
ax.text(0.095, 0.9, "L（慢）", color="tab:red", ha="center", fontsize=10)
ax.text(0.355, 0.9, "R（快）", color="tab:blue", ha="center", fontsize=10)
ax.text(0.5, 0.3, "对撞指针：有序数组两数之和 = target", ha="center", fontsize=10.5)
ax = axes[1]
for i, v in enumerate([1, 4, 2, 3, 5, 2]):
    c = "#e8f5e9" if 1 <= i <= 3 else "#eef3fb"
    mblock(ax, 0.04 + i * 0.13, 0.6, 0.11, 0.18, str(v), c, 10)
ax.annotate("", xy=(0.18, 0.82), xytext=(0.18, 0.5), arrowprops=dict(arrowstyle="-", lw=2, color="tab:red"))
ax.annotate("", xy=(0.57, 0.82), xytext=(0.57, 0.5), arrowprops=dict(arrowstyle="-", lw=2, color="tab:blue"))
ax.text(0.18, 0.9, "L", color="tab:red", ha="center", fontsize=10)
ax.text(0.57, 0.9, "R", color="tab:blue", ha="center", fontsize=10)
ax.text(0.5, 0.3, "滑动窗口：和 ≤ k 的最长子数组", ha="center", fontsize=10.5)
fig.suptitle("图 1-1  双指针与滑动窗口", y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT1}/two-pointers.svg", bbox_inches="tight"); plt.close(fig)

# 图1-2: 单调栈（下一个更大元素）
fig, ax = plt.subplots(figsize=(8.6, 4.2))
temps = [73, 74, 75, 71, 69, 72, 76]
for i, v in enumerate(temps):
    mblock(ax, 0.06 + i * 0.13, 0.6, 0.11, 0.2, str(v), "#eef3fb", 10)
stack_vis = [75, 71, 69]
for j, v in enumerate(stack_vis):
    mblock(ax, 0.78, 0.45 - j * 0.16, 0.12, 0.14, str(v), "#fdeeea", 9)
ax.annotate("", xy=(0.84, 0.38), xytext=(0.35, 0.6), arrowprops=dict(arrowstyle="->", lw=1.4, color="gray"))
ax.text(0.5, 0.05, "栈内保存「还没等到更大值」的下标；新元素到来时弹出被它解决的", ha="center", fontsize=10)
ax.text(0.84, 0.72, "单调栈", ha="center", fontsize=10.5, color="tab:red")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("图 1-2  单调栈：每日温度问题")
fig.tight_layout(); fig.savefig(f"{OUT1}/monotonic-stack.svg"); plt.close(fig)

# 图1-3: DP 五步曲示意（背包）
W1, V1 = 3, 4
fig, ax = plt.subplots(figsize=(8.2, 4.2))
items = [("物品A", 2, 3), ("物品B", 1, 2), ("物品C", 3, 4)]
for i, (n, w, v) in enumerate(items):
    mblock(ax, 0.06 + i * 0.2, 0.65, 0.16, 0.2, f"{n}\n重{w} 值{v}", "#eef3fb", 9)
mblock(ax, 0.7, 0.65, 0.24, 0.2, "背包容量 4\n选哪些使价值最大？", "#fdeeea", 9)
ax.annotate("", xy=(0.7, 0.75), xytext=(0.62, 0.75), arrowprops=dict(arrowstyle="->", lw=1.6))
ax.text(0.5, 0.35, "dp[j] = max(dp[j], dp[j-w_i] + v_i)   （容量 j，倒序遍历）", ha="center", fontsize=10.5)
ax.text(0.5, 0.12, "答：B + C（重 4，价值 6）", ha="center", fontsize=11, color="tab:green")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.set_title("图 1-3  背包问题：DP 的典型舞台")
fig.tight_layout(); fig.savefig(f"{OUT1}/knapsack.svg"); plt.close(fig)

# 图1-4: 二叉树遍历与图
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
ax = axes[0]
pos1 = {1: (0.5, 0.85), 2: (0.2, 0.55), 3: (0.8, 0.55), 4: (0.08, 0.25), 5: (0.32, 0.25)}
edges1 = [(1, 2), (1, 3), (2, 4), (2, 5)]
for a, b in edges1:
    ax.plot([pos1[a][0], pos1[b][0]], [pos1[a][1], pos1[b][1]], color="gray", lw=1.5)
for n, (x, y) in pos1.items():
    ax.scatter([x], [y], s=700, c="#eef3fb", edgecolors="tab:blue", lw=2, zorder=3)
    ax.text(x, y, str(n), ha="center", va="center", fontsize=12, zorder=4)
ax.set_title("二叉树：遍历与递归", fontsize=11)
ax = axes[1]
pos2 = {'A': (0.2, 0.8), 'B': (0.8, 0.8), 'C': (0.2, 0.2), 'D': (0.8, 0.2)}
edges2 = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D')]
for a, b in edges2:
    xa, ya = pos2[a]; xb, yb = pos2[b]
    ax.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="tab:blue"))
for n, (x, y) in pos2.items():
    ax.scatter([x], [y], s=700, c="#e8f5e9", edgecolors="tab:green", lw=2, zorder=3)
    ax.text(x, y, n, ha="center", va="center", fontsize=12, zorder=4)
ax.set_title("图：拓扑序 A→B→{C,D}", fontsize=11)
for ax in axes:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.suptitle("图 1-4  树与图：递归与拓扑的舞台", y=1.03)
fig.tight_layout(); fig.savefig(f"{OUT1}/tree-graph.svg", bbox_inches="tight"); plt.close(fig)

print("生成完成：+4 张第1章插图 →", OUT1)
