"""Illustrations: (1) the two local models and a worked scalar example; (2) the hard chain."""
import sys, os, csv
from paths import output_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from gnopt import hard, methods, plotstyle as ps
from gnopt.kernels import DenseFactor
import matplotlib.pyplot as plt

OUT = output_path("data")
FIG = output_path("figures")
ps.setup()

# ------------------------------------------------------------------ worked example (Example 1 of the paper)
class Scalar:
    """F(x) = (x+1) + 2(x+1)/(1+(x+1)^2): root x* = -1, 3/4 <= F' <= 3, Lip(F') <= 6."""
    n = m = 1
    x0 = np.array([0.0])
    def F(self, x):
        y = x + 1.0
        return y + 2 * y / (1 + y * y)
    def J(self, x):
        y = x[0] + 1.0
        return np.array([[1 + 2 * (1 - y * y) / (1 + y * y) ** 2]])
P = Scalar(); L, mu = 6.0, 9.0 / 16.0
x = P.x0.copy(); newton = [abs(P.F(x)[0])]
for _ in range(8):
    x = x - P.F(x) / P.J(x)[0]
    newton.append(abs(P.F(x)[0]))
H1 = methods.gauss_newton(P, P.x0, "three_squares", L_fixed=L, tol=1e-15, max_iter=12)
H2 = methods.gauss_newton(P, P.x0, "norm", L_fixed=L, tol=1e-15, max_iter=12)
H3 = methods.gauss_newton(P, P.x0, "three_squares", L0=1.0, tol=1e-15, max_iter=12)
with open(os.path.join(OUT, "example_scalar.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh); w.writerow(["k", "undamped_newton", "three_squares_L6", "norm_gn_L6", "three_squares_adaptive"])
    for k in range(9):
        g = lambda H: f"{H.col('f')[k]:.3e}" if k < len(H.rows) else ""
        w.writerow([k, f"{newton[k]:.3e}", g(H1), g(H2), g(H3)])

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5))
ax = axes[0]
xs = np.linspace(-2.6, 0.6, 600)
f = np.abs([P.F(np.array([t]))[0] for t in xs])
r0 = P.F(P.x0)[0]; j0 = P.J(P.x0)[0, 0]; f0 = abs(r0)
lin = np.abs(r0 + j0 * xs)
psi = lin + 0.5 * L * xs ** 2
psih = 0.5 * f0 + lin ** 2 / (2 * f0) + 0.5 * L * xs ** 2
ax.plot(xs, f, color=ps.INK, lw=1.8, label="$f(y)=|F(y)|$")
ax.plot(xs, psi, color=ps.STYLE["norm"]["color"], lw=1.4, label="norm model $\\psi_{x,L}$")
ax.plot(xs, psih, color=ps.STYLE["three_squares"]["color"], lw=1.4, label="three-squares model $\\hat\\psi_{x,L}$")
ax.plot(xs, lin, color=ps.MUTED, lw=1.0, ls="--", label="$|F(x)+F'(x)(y-x)|$")
fac = DenseFactor(P.J(P.x0), P.F(P.x0))
hn = fac.step(fac.norm_shift(L)[0])[0]; ht = fac.step(L * f0)[0]
ax.plot([hn], [abs(r0 + j0 * hn) + 0.5 * L * hn ** 2], marker="s", color=ps.STYLE["norm"]["color"], markeredgecolor="white", ms=6)
ax.plot([ht], [0.5 * f0 + (r0 + j0 * ht) ** 2 / (2 * f0) + 0.5 * L * ht ** 2], marker="o", color=ps.STYLE["three_squares"]["color"], markeredgecolor="white", ms=6)
ax.plot([0], [f0], marker="o", color=ps.INK, ms=4)
ax.annotate("$x$", (0, f0), textcoords="offset points", xytext=(5, 4), fontsize=9)
ax.annotate("undamped step", (-2.0, 0.03), textcoords="offset points", xytext=(-4, 16), fontsize=7, color=ps.INK2,
            arrowprops=dict(arrowstyle="-", color=ps.MUTED, lw=0.6))
ax.set_ylim(0, 5.6); ax.set_xlim(-2.6, 0.6)
ax.set_xlabel("$y$"); ax.set_title("(a) local models at $x=0$")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), ncol=1, fontsize=7, frameon=True, facecolor="white",
          edgecolor="none", framealpha=0.92, borderpad=0.2)
ax = axes[1]
ks = np.arange(9)
ax.plot(ks, newton, color=ps.STYLE["dgn"]["color"], marker="D", markeredgecolor="white", markeredgewidth=0.6, label="undamped Gauss–Newton")
ps.line(ax, H1.col("k"), np.maximum(H1.col("f"), 1e-17), "three_squares", every=1, label="three squares, $L=6$")
ps.line(ax, H2.col("k"), np.maximum(H2.col("f"), 1e-17), "norm", every=1, label="norm GN, $L=6$")
ax.axhline(mu / L, color=ps.MUTED, lw=0.8, ls=":"); ax.text(6.9, mu / L * 1.6, "$\\mu/L$", fontsize=7.5, color=ps.INK2)
ax.set_yscale("log"); ax.set_ylim(1e-17, 20); ax.set_xlim(0, 8)
ax.set_xlabel("iteration $k$"); ax.set_ylabel("$|F(x_k)|$"); ax.set_title("(b) iterates from $x_0=0$"); ax.legend(loc="lower left")
fig.subplots_adjust(left=0.07, right=0.995, top=0.9, bottom=0.17, wspace=0.26)
fig.savefig(os.path.join(FIG, "fig_models.pdf")); fig.savefig(os.path.join(FIG, "fig_models.png"), dpi=130)

# ------------------------------------------------------------------ the hard chain
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.45), gridspec_kw=dict(width_ratios=[1, 1.15, 1.1]))
ax = axes[0]
t = np.linspace(-3, 3, 601)
ax.plot(t, hard.Phi(t), color="#2a78d6", lw=1.8, label="$\\Phi$")
ax.plot(t, hard.Psi(t), color="#eb6834", lw=1.8, label="$\\Psi$")
ax.plot(t, hard.a_fun(t), color="#1baf7a", lw=1.4, label="$a$")
ax.plot(t, hard.s_fun(t), color="#eda100", lw=1.4, label="$s$")
ax.set_xlabel("$t$"); ax.set_title("(a) scalar blocks"); ax.legend(loc="upper left", ncol=2); ax.set_ylim(-2.7, 3.3)
ax = axes[1]
u = np.linspace(-1.5, 5.5, 281); v = np.linspace(-2.5, 5.0, 301)
U, V = np.meshgrid(u, v)
Z = np.array([[hard.echain(np.array([a_, b_])) + 6.0 for a_ in u] for b_ in v])
cs = ax.contourf(U, V, Z, levels=np.linspace(-10, 12, 23), cmap="Blues_r", extend="both")
ax.contour(U, V, Z, levels=[0.0], colors=[ps.INK], linewidths=1.2)
ax.axhline(0, color="white", lw=0.8, ls=":")
x = np.zeros(2); path = [x.copy()]
for _ in range(400):
    g = hard.echain_grad(x); x = x - 0.05 * g / np.linalg.norm(g); path.append(x.copy())
    if hard.echain(x) + 6.0 <= 0: break
path = np.array(path)
ax.plot(path[:, 0], path[:, 1], color="#eb6834", lw=1.6)
ax.plot([0], [0], marker="o", color="#eb6834", ms=4)
ax.text(0.1, -0.75, "$x_0$", fontsize=8, color=ps.INK)
ax.text(3.3, 4.2, "$F=0$", fontsize=8, color=ps.INK)
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_title("(b) chain with elbow, $T=2$"); ax.grid(False)
cb = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.03, ticks=[-8, 0, 8]); cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False)
ax = axes[2]
T = 12
I = hard.nondegenerate_instance(T, L=1.0, mu=1.0)
def support_trace(run):
    xs_, sup = [], []
    orig_J = I.J
    def Jwrap(x):
        sup.append(int(np.count_nonzero(x)))
        return orig_J(x)
    I.J = Jwrap; run(); I.J = orig_J
    return np.array(sup)
s_norm = support_trace(lambda: methods.gauss_newton(I, I.x0, "norm", L_fixed=1.0, tol=1e-9, max_iter=500))
s_ts = support_trace(lambda: methods.gauss_newton(I, I.x0, "three_squares", L_fixed=1.0, tol=1e-9, max_iter=500))
s_dgn = support_trace(lambda: methods.damped_gauss_newton(I, I.x0, tol=1e-9, max_iter=500))
kk = np.arange(0, 70)
ax.plot(kk, np.minimum(kk, T), color=ps.INK, lw=0.9, ls="--", label="bound $|\\mathrm{supp}\\,x_k|\\leq k$")
ax.step(np.arange(len(s_dgn)), s_dgn, where="post", color=ps.STYLE["dgn"]["color"], lw=1.6, label="damped Gauss–Newton")
ax.step(np.arange(len(s_norm)), s_norm, where="post", color=ps.STYLE["norm"]["color"], lw=1.6, label="norm GN")
ax.step(np.arange(len(s_ts)), s_ts, where="post", color=ps.STYLE["three_squares"]["color"], lw=1.6, label="three squares")
ax.set_xlim(0, 69); ax.set_ylim(0, T + 0.6)
ax.set_xlabel("oracle call $k$"); ax.set_ylabel("nonzero coordinates of $x_k$"); ax.set_title("(c) one coordinate per call, $T=12$")
ax.legend(loc="lower right", fontsize=6.8)
fig.subplots_adjust(left=0.06, right=0.995, top=0.9, bottom=0.18, wspace=0.48)
fig.savefig(os.path.join(FIG, "fig_chain.pdf")); fig.savefig(os.path.join(FIG, "fig_chain.png"), dpi=130)
print("newton", [f"{v:.2e}" for v in newton[:6]])
print("3sq L=6", [f"{v:.2e}" for v in H1.col("f")])
print("norm L=6", [f"{v:.2e}" for v in H2.col("f")])
print("3sq adaptive", [f"{v:.2e}" for v in H3.col("f")], int(H3.rows[-1]["n_res"]))
print("supports", s_dgn[:14], s_norm[:20])
