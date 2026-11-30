"""Experiment 2: Nesterov's test systems F_1 = x_1 - 1, F_i = x_i - phi(x_{i-1})
(Chebyshev and trigonometric oscillators) from the starting point x0 = (-1, 1, ..., 1) + perturbation."""
import sys, os, csv, time
from paths import output_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from scipy.optimize import least_squares
from gnopt import methods, problems, plotstyle as ps
import matplotlib.pyplot as plt

OUT = output_path("data")
FIG = output_path("figures")
ps.setup()
TOL = 1e-10
CAP = 40000

def solvers(P, x0):
    return {
        "three_squares": lambda: methods.gauss_newton(P, x0, "three_squares", L0=1.0, tol=TOL, max_iter=CAP),
        "norm":          lambda: methods.gauss_newton(P, x0, "norm", L0=1.0, tol=TOL, max_iter=CAP),
        "lm":            lambda: methods.levenberg_marquardt(P, x0, tol=TOL, max_iter=CAP),
        "dgn":           lambda: methods.damped_gauss_newton(P, x0, tol=TOL, max_iter=CAP),
        "gd":            lambda: methods.gradient_method(P, x0, tol=TOL, max_iter=CAP),
    }

rows, curves = [], {}
cases = [("chebyshev", n) for n in (4, 5, 6, 7, 8, 9, 10)] + [("trig", n) for n in (5, 10, 20, 40)]
for kind, n in cases:
    P = problems.Oscillator(n, kind)
    rng = np.random.default_rng(100 + n)
    x0 = P.x0 + 0.05 * rng.standard_normal(n)       # generic start near Nesterov's point
    f0 = np.linalg.norm(P.F(x0))
    for key, run in solvers(P, x0).items():
        t = time.perf_counter(); H = run(); el = time.perf_counter() - t
        last = H.rows[-1]
        rr = P.F(H.x); JJ = P.J(H.x); ff = np.linalg.norm(rr)
        rows.append(dict(problem=kind, n=n, method=key, f0=f0, f_final=last["f"], linearizations=int(last["n_lin"]),
                         extra_residuals=int(last["n_res"]), solved=int(last["f"] <= TOL),
                         grad_norm=float(np.linalg.norm(JJ.T @ rr) / ff) if ff > 0 else 0.0,
                         smin=float(np.linalg.svd(JJ, compute_uv=False)[-1]), seconds=round(el, 3)))
        if (kind, n) == ("chebyshev", 8):
            curves[(kind, key)] = (H.col("n_lin"), H.col("f"))
        print(kind, n, key, int(last["n_lin"]), int(last["n_res"]), f"{last['f']:.1e}", f"{el:.2f}s")
    # MINPACK reference
    t = time.perf_counter()
    res = least_squares(P.F, x0, jac=P.J, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=CAP)
    el = time.perf_counter() - t
    fin = np.linalg.norm(res.fun)
    JJ = P.J(res.x)
    rows.append(dict(problem=kind, n=n, method="minpack_lm", f0=f0, f_final=fin, linearizations=int(res.njev),
                     extra_residuals=int(res.nfev - res.njev), solved=int(fin <= TOL),
                     grad_norm=float(np.linalg.norm(JJ.T @ res.fun) / fin) if fin > 0 else 0.0,
                     smin=float(np.linalg.svd(JJ, compute_uv=False)[-1]), seconds=round(el, 3)))
    print(kind, n, "minpack", res.njev, res.nfev, f"{fin:.1e}")
with open(os.path.join(OUT, "exp2_oscillators.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7))
ax = axes[0]
for key in ("three_squares", "norm", "lm", "dgn", "gd"):
    x, y = curves[("chebyshev", key)]
    ps.line(ax, np.maximum(x, 1), np.maximum(y, 1e-16), key)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-13, None)
ax.set_xlabel("linearizations"); ax.set_ylabel("residual $\\|F(x_k)\\|$"); ax.set_title("(a) Chebyshev oscillator, $n=8$")
ax = axes[1]
for key in ("three_squares", "norm", "lm"):
    sel = [r for r in rows if r["problem"] == "chebyshev" and r["method"] == key and r["solved"]]
    ps.line(ax, [r["n"] for r in sel], [r["linearizations"] for r in sel], key, every=1)
sel = [r for r in rows if r["problem"] == "chebyshev" and r["method"] == "minpack_lm" and r["solved"]]
ax.plot([r["n"] for r in sel], [r["linearizations"] for r in sel], color=ps.INK2, marker="x", ls="-.", lw=1.2, label="MINPACK LM")
ax.set_yscale("log"); ax.set_xlabel("dimension $n$"); ax.set_ylabel("linearizations to $\\|F\\|\\leq10^{-10}$")
ax.set_title("(b) Chebyshev oscillator, growth with $n$")
h, l = axes[0].get_legend_handles_labels()
h2, l2 = axes[1].get_legend_handles_labels()
h.append(h2[-1]); l.append(l2[-1])
fig.subplots_adjust(left=0.085, right=0.995, top=0.9, bottom=0.36, wspace=0.3)
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.4)
fig.savefig(os.path.join(FIG, "exp2_oscillators.pdf")); fig.savefig(os.path.join(FIG, "exp2_oscillators.png"), dpi=130)
print("done")
