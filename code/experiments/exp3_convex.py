"""Experiment 3: convex composite problems (Assumption C).
(a) worst-case convex instances (one convex inequality with Chebyshev spectrum): linearizations needed
    to reduce f(x0) by the factor 7 as a function of sqrt(L delta0 / gamma^2);
(b) intersection of ellipsoids with a small Slater margin: residual of the inequality system."""
import sys, os, csv
from paths import output_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from gnopt import convex, plotstyle as ps
import matplotlib.pyplot as plt

OUT = output_path("data")
FIG = output_path("figures")
ps.setup()
merit = convex.PosPartMerit()

def first_hit(H, level):
    f = H.col("f"); nl = H.col("n_lin")
    idx = np.nonzero(f <= level)[0]
    return int(nl[idx[0]]) if idx.size else -1

# ---------------------------------------------------------------- (a) Chebyshev instances
rows = []
for kappa in [25.0, 100.0, 400.0, 1600.0, 6400.0, 25600.0]:
    k = int(np.floor(0.5 * np.sqrt(kappa)))              # Theorem (lower bound for sharp problems)
    P = convex.chebyshev_instance(k, kappa, L=1.0, delta=1.0)
    f0, mu = P.info["f0"], P.info["mu"]
    target = f0 / 7.0
    cap = int(60 * kappa) + 200
    runs = {
        "norm":        lambda: convex.prox_linear(P, merit, P.x0, L_fixed=1.0, tol=1e-9, max_iter=cap),
        "agn":         lambda: convex.accelerated_gn(P, merit, P.x0, L_fixed=1.0, tol=1e-9, max_iter=cap),
        "agn_restart": lambda: convex.accelerated_gn(P, merit, P.x0, L_fixed=1.0, tol=1e-9, max_iter=cap, restart="level"),
        "norm_adaptive":        lambda: convex.prox_linear(P, merit, P.x0, L0=1.0, tol=1e-9, max_iter=cap),
        "agn_restart_adaptive": lambda: convex.accelerated_gn(P, merit, P.x0, L0=1.0, tol=1e-9, max_iter=cap, restart="level"),
    }
    for key, run in runs.items():
        H = run()
        n1, n2 = first_hit(H, target), first_hit(H, 1e-9)
        assert n1 == -1 or n1 > k, (key, kappa, n1, k)          # no span method reaches the target within k calls
        rows.append(dict(kappa=kappa, k_lower=k, sqrt_Ldelta0_over_gamma2=np.sqrt(1.0 * f0 / mu), method=key,
                         lin_to_f0_over_7=n1, lin_to_1e_9=n2, extra_residuals=int(H.rows[-1]["n_res"])))
        print(f"kappa={kappa:8.0f} k={k:3d} {key:12s} target {n1:7d} final {n2:7d}")
with open(os.path.join(OUT, "exp3_chebyshev.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---------------------------------------------------------------- (b) intersection of ellipsoids
rng = np.random.default_rng(7)
n, m, eta = 100, 3, 0.01
Qs, cs, rhos = [], [], []
for i in range(m):
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = np.exp(rng.uniform(np.log(1e-5), 0.0, size=n))
    Q = (U * ev) @ U.T
    c = rng.standard_normal(n); c *= 2.0 / np.linalg.norm(c)
    Qs.append(Q); cs.append(c); rhos.append(0.5 * c @ Q @ c * (1.0 + eta))     # z = 0 is strictly feasible
Qs, cs, rhos = np.array(Qs), np.array(cs), np.array(rhos)
class Ell:
    def F(self, x):
        d = x[None, :] - cs
        return 0.5 * np.einsum("ij,ijk,ik->i", d, Qs, d) - rhos
    def J(self, x):
        d = x[None, :] - cs
        return np.einsum("ijk,ik->ij", Qs, d)
E = Ell()
x0 = rng.standard_normal(n); x0 *= 20.0 / np.linalg.norm(x0)
curves = {}
for key, run in {
    "norm":        lambda: convex.prox_linear(E, merit, x0, L0=1.0, tol=1e-11, max_iter=4000),
    "agn":         lambda: convex.accelerated_gn(E, merit, x0, L0=1.0, tol=1e-11, max_iter=4000),
    "agn_restart": lambda: convex.accelerated_gn(E, merit, x0, L0=1.0, tol=1e-11, max_iter=4000, restart="level"),
}.items():
    H = run()
    curves[key] = (H.col("n_lin"), H.col("f"))
    print("ellipsoids", key, "linearizations", int(H.rows[-1]["n_lin"]), "extra residuals", int(H.rows[-1]["n_res"]), f"f={H.rows[-1]['f']:.2e}")
with open(os.path.join(OUT, "exp3_ellipsoids.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh); w.writerow(["method", "linearizations", "f"])
    for key, (x, y) in curves.items():
        for a, b in zip(x, y):
            w.writerow([key, int(a), f"{b:.6e}"])

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7))
ax = axes[0]
labels = {"norm": "Gauss–Newton (prox-linear)", "agn": ps.STYLE["agn"]["label"], "agn_restart": ps.STYLE["agn_restart"]["label"]}
for key in ("norm", "agn", "agn_restart"):
    sel = [r for r in rows if r["method"] == key and r["lin_to_f0_over_7"] > 0]
    ps.line(ax, [r["sqrt_Ldelta0_over_gamma2"] for r in sel], [r["lin_to_f0_over_7"] for r in sel], key, every=1, label=labels[key])
xs = np.array(sorted(set(r["sqrt_Ldelta0_over_gamma2"] for r in rows)))
ax.plot(xs, [r["k_lower"] for r in rows if r["method"] == "norm"], color=ps.INK, lw=0.9, ls="--", label="lower bound $N>k$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("$\\sqrt{L\\delta_0/\\gamma^{2}}$"); ax.set_ylabel("linearizations to $f\\leq f(x_0)/7$")
ax.set_title("(a) worst-case convex instances")
ax = axes[1]
for key in ("norm", "agn", "agn_restart"):
    x, y = curves[key]
    ps.line(ax, np.maximum(x, 1), np.maximum(y, 1e-13), key, label=labels[key])
ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xlabel("linearizations"); ax.set_ylabel("residual $\\|[F(x_k)]_+\\|$")
ax.set_title("(b) intersection of 3 ellipsoids in $\\mathbb{R}^{100}$")
h, l = axes[0].get_legend_handles_labels()
fig.subplots_adjust(left=0.085, right=0.995, top=0.9, bottom=0.33, wspace=0.3)
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.4)
fig.savefig(os.path.join(FIG, "exp3_convex.pdf")); fig.savefig(os.path.join(FIG, "exp3_convex.png"), dpi=130)
print("done")
