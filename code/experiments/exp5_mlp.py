"""Fit a one-hidden-layer tanh network by nonlinear least squares.

The scikit-learn diabetes dataset has 442 observations with 10 features and
one residual per observation. The network with four hidden units has 49
parameters, and the network with 48 hidden units has 577 parameters.
"""
import sys, os, csv, time
from paths import output_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from sklearn.datasets import load_diabetes
from gnopt import methods, problems, plotstyle as ps
import matplotlib.pyplot as plt

OUT = output_path("data")
FIG = output_path("figures")
ps.setup()
data = load_diabetes()
A = (data.data - data.data.mean(0)) / data.data.std(0)
b = (data.target - data.target.mean()) / data.target.std()
N = A.shape[0]

def grad_f2(P, w):
    """Gradient J^T r of ||F||^2 / 2 by back-propagation (no Jacobian is formed)."""
    W1, b1, w2, b2 = P.unpack(w)
    Z = np.tanh(P.A @ W1.T + b1)
    r = Z @ w2 + b2 - P.b
    D = (1 - Z * Z) * w2 * r[:, None]
    return np.concatenate([(D.T @ P.A).ravel(), D.sum(0), Z.T @ r, [r.sum()]]), r

def adam(P, w0, lr, steps):
    w = w0.copy(); m = np.zeros_like(w); v = np.zeros_like(w)
    H = methods.History(); H.add(k=0, f=float(np.linalg.norm(P.F(w))), n_lin=0)
    for k in range(1, steps + 1):
        g, r = grad_f2(P, w); g = g / P.N
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w = w - lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
        if k % 10 == 0 or k == steps:
            H.add(k=k, f=float(np.linalg.norm(P.F(w))), n_lin=k)
    return H

SEEDS = range(5)
BUD_GN, BUD_FO = 300, 30000
results = {}
summary = []
for regime, hidden in (("under", 4), ("over", 48)):
    for seed in SEEDS:
        P = problems.MLPLeastSquares(A, b, hidden, seed=seed)
        runs = {
            "three_squares": lambda: methods.gauss_newton(P, P.x0, "three_squares", L0=1.0, tol=1e-10, max_iter=BUD_GN),
            "norm":          lambda: methods.gauss_newton(P, P.x0, "norm", L0=1.0, tol=1e-10, max_iter=BUD_GN),
            "lm":            lambda: methods.levenberg_marquardt(P, P.x0, tol=1e-10, max_iter=2 * BUD_GN, max_lin=BUD_GN),
            "adam":          lambda: min((adam(P, P.x0, lr, BUD_FO) for lr in (1e-3, 1e-2, 1e-1)), key=lambda h: h.rows[-1]["f"]),
        }
        for key, run in runs.items():
            t = time.perf_counter(); H = run(); el = time.perf_counter() - t
            results[(regime, key, seed)] = (H.col("n_lin"), H.col("f") / np.sqrt(N), H.col("time"))
            last = H.rows[-1]
            summary.append(dict(regime=regime, hidden=hidden, parameters=P.n, residuals=P.m, method=key, seed=seed,
                                rms_final=last["f"] / np.sqrt(N), oracle_calls=int(last["n_lin"]),
                                extra_residuals=int(last.get("n_res", 0)), seconds=round(el, 2)))
            print(regime, seed, key, f"rms {last['f'] / np.sqrt(N):.3e}", int(last["n_lin"]), f"{el:.1f}s", flush=True)
with open(os.path.join(OUT, "exp5_mlp.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)

with open(os.path.join(OUT, "exp5_mlp_curves.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh); w.writerow(["regime", "method", "seed", "oracle_calls", "rms_residual", "seconds"])
    for (regime, key, seed), (x, y, t) in results.items():
        for a_, b_, c_ in zip(x, y, t):
            w.writerow([regime, key, seed, int(a_), f"{b_:.6e}", f"{c_:.4f}"])
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7))
for ax, (regime, title) in zip(axes, (("under", "(a) 49 parameters, 442 residuals"), ("over", "(b) 577 parameters, 442 residuals"))):
    for key in ("three_squares", "norm", "lm", "adam"):
        st = ps.STYLE[key]
        for seed in SEEDS:
            x, y, _ = results[(regime, key, seed)]
            ax.plot(np.maximum(x, 1), np.maximum(y, 1e-12), color=st["color"], lw=1.0, alpha=0.55 if seed else 1.0,
                    label=(st["label"] + (" (first-order)" if key == "adam" else "")) if seed == 0 else None)
    ax.set_xscale("log")
    if regime == "over":
        ax.set_yscale("log")
    else:
        ax.set_ylim(0.55, 1.05)
    ax.set_xlabel("oracle calls")
    ax.set_ylabel(r"RMS residual $\|F(x_k)\|/\sqrt{N}$")
    ax.set_title(title)
h, l = axes[0].get_legend_handles_labels()
fig.subplots_adjust(left=0.085, right=0.995, top=0.9, bottom=0.33, wspace=0.3)
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.4)
fig.savefig(os.path.join(FIG, "exp5_mlp.pdf")); fig.savefig(os.path.join(FIG, "exp5_mlp.png"), dpi=130)
print("done")
