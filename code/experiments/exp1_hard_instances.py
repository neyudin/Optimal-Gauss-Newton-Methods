"""Experiment 1: the lower-bound instances.  (a) nondegenerate chain: linearizations needed to bring
the residual below mu/L as a function of T ~ L f0 / mu.  (b) stationarity chain: linearizations
needed to make the gradient mapping <= eps as a function of T ~ L Delta / eps^2."""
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

def first_hit(H, level):
    f = H.col("f"); nl = H.col("n_lin")
    idx = np.nonzero(f <= level)[0]
    return int(nl[idx[0]]) if idx.size else -1

# ---------------------------------------------------------------- (a) nondegenerate chain
L, mu = 1.0, 1.0
Ts = [4, 8, 16, 32, 64, 128, 256]
runs = {
    "three_squares": lambda P: methods.gauss_newton(P, P.x0, "three_squares", L_fixed=L, tol=1e-9, max_iter=200000),
    "norm":          lambda P: methods.gauss_newton(P, P.x0, "norm", L_fixed=L, tol=1e-9, max_iter=200000),
    "lm":            lambda P: methods.levenberg_marquardt(P, P.x0, tol=1e-9, max_iter=200000),
    "dgn":           lambda P: methods.damped_gauss_newton(P, P.x0, tol=1e-9, max_iter=200000),
    "gd":            lambda P: methods.gradient_method(P, P.x0, tol=1e-9, max_iter=400000),
}
rows, curves = [], {}
for T in Ts:
    P = hard.nondegenerate_instance(T, L=L, mu=mu)
    f0 = P.info["f0"]
    for key, run in runs.items():
        H = run(P)
        n_basin = first_hit(H, mu / L)           # residual below mu / L
        n_final = first_hit(H, 1e-9)
        assert n_basin == -1 or n_basin >= T, (key, T, n_basin)   # no span method can beat T
        rows.append(dict(T=T, f0=f0, Lf0_over_mu=L * f0 / mu, method=key, lin_to_basin=n_basin,
                         lin_to_final=n_final, res_evals=int(H.rows[-1]["n_res"])))
        if T == 32:
            curves[key] = (H.col("n_lin"), H.col("f"))
        print(f"T={T:4d} {key:14s} basin {n_basin:6d} final {n_final:6d}")
with open(os.path.join(OUT, "exp1_nondegenerate.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.75))
ax = axes[0]
for key in runs:
    x, y = curves[key]
    ps.line(ax, x, np.maximum(y, 1e-12), key, every=max(1, len(x) // 6))
ax.axhline(mu / L, color=ps.MUTED, lw=0.8, ls=":")
ax.axvline(32, color=ps.INK, lw=0.9, ls="--")
ax.text(36, 2e-11, "lower bound $N\\geq T$", fontsize=7, color=ps.INK2, va="bottom")
ax.text(118, 2.2, "$\\mu/L$", fontsize=7.5, color=ps.INK2)
ax.set_yscale("log"); ax.set_xlabel("linearizations"); ax.set_ylabel("residual $\\|F(x_k)\\|$")
ax.set_title("(a) one instance, $T=32$")
ax = axes[1]
for key in runs:
    xs = [r["Lf0_over_mu"] for r in rows if r["method"] == key and r["lin_to_basin"] > 0]
    ys = [r["lin_to_basin"] for r in rows if r["method"] == key and r["lin_to_basin"] > 0]
    ps.line(ax, xs, ys, key, every=1)
xx = np.array([rows[0]["Lf0_over_mu"], rows[-1]["Lf0_over_mu"]])
ax.plot(xx, (xx / 17 + 2.5) / 3, color=ps.INK, lw=0.9, ls="--", label="lower bound $N\\geq T$")
ax.plot(xx, 2 * xx, color=ps.INK, lw=0.9, ls=":", label="guaranteed upper bound")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("$L f(x_0)/\\mu$"); ax.set_ylabel("linearizations to $\\|F\\|\\leq\\mu/L$")
ax.set_title("(b) nondegenerate chain")

# ---------------------------------------------------------------- (b) stationarity chain
eps = 1.0
rows_b = []
for T in Ts:
    P = hard.stationarity_instance(T, L=L, eps=eps)
    gap = P.info["gap"]
    for key in ("three_squares", "norm"):
        x = P.x0.copy(); n = 0; hit = -1
        while n < 400000:
            r = P.F(x)
            fac = DenseFactor(P.J(x), r)
            n += 1
            norm_shift, _ = fac.norm_shift(L)
            norm_step = fac.step(norm_shift)
            if L * np.linalg.norm(norm_step) <= eps:
                hit = n
                break
            step = fac.step(L * np.linalg.norm(r)) if key == "three_squares" else norm_step
            x = x + step
        assert hit == -1 or hit >= T
        rows_b.append(dict(T=T, gap=gap, Lgap_over_eps2=L * gap / eps ** 2, method=key, lin_to_stationarity=hit))
        print(f"T={T:4d} {key:14s} stationarity {hit}")
with open(os.path.join(OUT, "exp1_stationarity.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_b[0].keys())); w.writeheader(); w.writerows(rows_b)
ax = axes[2]
for key in ("three_squares", "norm"):
    xs = [r["Lgap_over_eps2"] for r in rows_b if r["method"] == key]
    ys = [r["lin_to_stationarity"] for r in rows_b if r["method"] == key]
    ps.line(ax, xs, ys, key, every=1)
xx = np.array([rows_b[0]["Lgap_over_eps2"], rows_b[-1]["Lgap_over_eps2"]])
ax.plot(xx, (xx / 272 + 1.5) / 3, color=ps.INK, lw=0.9, ls="--")
ax.plot(xx, 2 * xx, color=ps.INK, lw=0.9, ls=":")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("$L\\Delta/\\varepsilon^{2}$"); ax.set_ylabel("linearizations to $\\mathcal{G}_L\\leq\\varepsilon$")
ax.set_title("(c) stationarity chain")
h, l = axes[1].get_legend_handles_labels()
fig.subplots_adjust(left=0.085, right=0.995, top=0.9, bottom=0.36, wspace=0.5)
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.4)
fig.savefig(os.path.join(FIG, "exp1_hard_instances.pdf"))
fig.savefig(os.path.join(FIG, "exp1_hard_instances.png"), dpi=130)
print("done")
