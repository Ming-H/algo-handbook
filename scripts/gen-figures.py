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
ax.set_title("图 3-1  sigmoid 函数及其导数")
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
ax.set_title("图 3-2  逻辑回归的概率输出与线性决策边界")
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
fig.suptitle("图 3-3  交叉熵与均方误差的损失及梯度对比", y=1.02)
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
ax.set_title("图 3-4  数值演算示例：梯度下降的迭代轨迹")
fig.tight_layout(); fig.savefig(f"{OUT}/gd-trajectory.svg"); plt.close(fig)

print("生成完成：sigmoid / decision-boundary / ce-vs-mse / gd-trajectory →", OUT)
