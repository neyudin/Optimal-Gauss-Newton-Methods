"""Experiment 4: linear algebra of the subproblems.
(a) one factorization for all shifts versus refactorization at every shift;
(b) one Krylov (Golub-Kahan) space for all shifts: error of the projected step versus the number of
    products, compared with the sqrt(kappa) prediction;
(c) sketch-and-precondition for a tall ill-conditioned Jacobian: LSQR iterations for several shifts."""
import sys, os, csv, time
from paths import output_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from scipy.linalg import cho_factor, cho_solve, svd
from scipy.sparse.linalg import lsqr, LinearOperator
from gnopt.kernels import DenseFactor, golub_kahan
from gnopt import plotstyle as ps
import matplotlib.pyplot as plt

OUT = output_path("data")
FIG = output_path("figures")
ps.setup()
rng = np.random.default_rng(11)

def best_of(fun, rep=3):
    ts = []
    for _ in range(rep):
        t = time.perf_counter(); fun(); ts.append(time.perf_counter() - t)
    return min(ts)

# ---------------------------------------------------------------- (a) shifted solves
from scipy.linalg import hessenberg, solveh_banded
rows_a = []
n = 800; m = 2 * n
J = rng.standard_normal((m, n)) / np.sqrt(m); r = rng.standard_normal(m)
for NS in (1, 2, 4, 8, 16, 32, 64):
    shifts = np.logspace(-6, 0, NS)
    def svd_once():
        fac = DenseFactor(J, r)
        for lam in shifts:
            fac.step(lam)
    def chol_each():
        G = J.T @ J; g = J.T @ r
        for lam in shifts:
            c = cho_factor(G + lam * np.eye(n), check_finite=False)
            cho_solve(c, -g, check_finite=False)
    def tridiag_once():
        G = J.T @ J; g = J.T @ r
        Hm, Q = hessenberg(G, calc_q=True, check_finite=False)      # tridiagonal for symmetric G
        d = np.diag(Hm).copy(); e = np.append(np.diag(Hm, -1), 0.0)
        gq = Q.T @ g
        for lam in shifts:
            Q @ solveh_banded(np.vstack([d + lam, e]), -gq, lower=True, check_finite=False)
    rows_a.append(dict(n=n, m=m, shifts=NS, svd_once_s=best_of(svd_once), cholesky_each_s=best_of(chol_each),
                       tridiagonal_once_s=best_of(tridiag_once)))
    print(rows_a[-1], flush=True)
fac = DenseFactor(J, r)
lam_star, newton_its = fac.norm_shift(1.0)
print("Newton iterations of the secular equation:", newton_its, flush=True)
with open(os.path.join(OUT, "exp4_shifted_solves.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_a[0].keys())); w.writeheader(); w.writerows(rows_a)

# ---------------------------------------------------------------- (b) one Krylov space for all shifts
m, n = 2000, 1000
U, _ = np.linalg.qr(rng.standard_normal((m, n))); V, _ = np.linalg.qr(rng.standard_normal((n, n)))
sv = np.logspace(0, -4, n)
J = (U * sv) @ V.T
r = rng.standard_normal(m)
exact = DenseFactor(J, r)
KMAX = 300
Vk, al, be = golub_kahan(lambda v: J @ v, lambda u: J.T @ u, r, KMAX)
shifts = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
ks = list(range(2, KMAX + 1, 2))
errs = {lam: [] for lam in shifts}
for k in ks:
    B = np.zeros((k + 1, k)); B[np.arange(k), np.arange(k)] = al[:k]; B[np.arange(1, k + 1), np.arange(k)] = be[1:k + 1]
    e1 = np.zeros(k + 1); e1[0] = be[0]
    small = DenseFactor(B, e1)
    for lam in shifts:
        hk = Vk[:, :k] @ small.step(lam); h = exact.step(lam)
        Jh = J @ (hk - h)
        errs[lam].append(np.sqrt(Jh @ Jh + lam * (hk - h) @ (hk - h)) / np.sqrt((J @ h) @ (J @ h) + lam * h @ h))
rows_b = []
for lam in shifts:
    e = np.array(errs[lam]); kappa = (sv[0] ** 2 + lam) / (sv[-1] ** 2 + lam)
    idx = np.nonzero(e <= 1e-6)[0]
    k6 = ks[idx[0]] if idx.size else -1
    pred = 0.5 * np.sqrt(kappa) * np.log(2e6)
    rows_b.append(dict(shift=lam, kappa=kappa, sqrt_kappa=np.sqrt(kappa), products_to_1e_6=2 * k6 if k6 > 0 else -1,
                       chebyshev_bound_products=2 * int(np.ceil(pred))))
    print(rows_b[-1], flush=True)
with open(os.path.join(OUT, "exp4_krylov.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_b[0].keys())); w.writeheader(); w.writerows(rows_b)

# ---------------------------------------------------------------- (c) sketch and precondition
m, n = 20000, 200
G = rng.standard_normal((m, n)) / np.sqrt(m)
V, _ = np.linalg.qr(rng.standard_normal((n, n)))
J = (G * np.logspace(0, -5, n)) @ V.T
r = rng.standard_normal(m)
t = time.perf_counter(); s_exact = svd(J, compute_uv=False); t_svd = time.perf_counter() - t
smax2 = s_exact[0] ** 2
t = time.perf_counter()
s_rows = 8 * n
bucket = rng.integers(0, s_rows, size=m); sign = rng.choice([-1.0, 1.0], size=m)
SJ = np.zeros((s_rows, n)); np.add.at(SJ, bucket, J * sign[:, None])
_, sR, VRt = svd(SJ, full_matrices=False)
t_sketch = time.perf_counter() - t
rows_c = []
for rel in (0.0, 1e-10, 1e-6, 1e-2):
    lam = rel * smax2
    damp = np.sqrt(lam)
    t = time.perf_counter()
    res = lsqr(J, -r, damp=damp, atol=1e-12, btol=1e-12, conlim=1e16, iter_lim=5000)
    t_plain = time.perf_counter() - t; it_plain = res[2]
    pdiag = 1.0 / np.sqrt(sR ** 2 + lam)
    def mv(z):
        h = VRt.T @ (pdiag * z)
        return np.concatenate([J @ h, damp * h])
    def rmv(y):
        return pdiag * (VRt @ (J.T @ y[:m] + damp * y[m:]))
    A = LinearOperator((m + n, n), matvec=mv, rmatvec=rmv, dtype=float)
    t = time.perf_counter()
    res2 = lsqr(A, np.concatenate([-r, np.zeros(n)]), atol=1e-12, btol=1e-12, conlim=1e16, iter_lim=20000)
    t_prec = time.perf_counter() - t; it_prec = res2[2]
    h1 = res[0]; h2 = VRt.T @ (pdiag * res2[0])
    href = DenseFactor(J, r).step(lam) if lam > 0 else np.linalg.lstsq(J, -r, rcond=None)[0]
    den = np.linalg.norm(J @ href)
    rows_c.append(dict(shift_rel=rel, lsqr_iters=int(it_plain), lsqr_seconds=round(t_plain, 3),
                       lsqr_err=float(np.linalg.norm(J @ (h1 - href)) / den),
                       sketched_iters=int(it_prec), sketched_seconds=round(t_prec, 3),
                       sketched_err=float(np.linalg.norm(J @ (h2 - href)) / den),
                       sketch_setup_seconds=round(t_sketch, 3), dense_svd_seconds=round(t_svd, 3)))
    print(rows_c[-1], flush=True)
with open(os.path.join(OUT, "exp4_sketching.csv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_c[0].keys())); w.writeheader(); w.writerows(rows_c)

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6))
ax = axes[0]
ns = [r_["shifts"] for r_ in rows_a]
mk = dict(markeredgecolor="white", markeredgewidth=0.6)
ax.plot(ns, [r_["cholesky_each_s"] for r_ in rows_a], color="#eb6834", marker="s", label="Cholesky at every shift", **mk)
ax.plot(ns, [r_["tridiagonal_once_s"] for r_ in rows_a], color="#2a78d6", marker="o", label="one tridiagonalization", **mk)
ax.plot(ns, [r_["svd_once_s"] for r_ in rows_a], color="#1baf7a", marker="^", label="one SVD", **mk)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("number of shifts $\\lambda$ solved for one linearization"); ax.set_ylabel("seconds")
ax.set_title("(a) dense shifted solves, $1600\\times 800$"); ax.legend(loc="lower right")
from matplotlib.ticker import NullFormatter
ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(0.02, 1.0)
ax = axes[1]
blues = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]       # sequential ramp: smaller shift = darker
for lam, c in zip(shifts, blues):
    ax.plot(2 * np.array(ks), errs[lam], color=c, lw=1.6, label=f"$\\lambda=10^{{{int(np.log10(lam))}}}$")
ax.set_yscale("log"); ax.set_ylim(1e-10, 2)
ax.set_xlabel("products with $J$ and $J^{\\top}$"); ax.set_ylabel("relative error of $h_k(\\lambda)$")
ax.set_title("(b) one Krylov space, five shifts"); ax.legend(loc="lower left", ncol=2)
fig.subplots_adjust(left=0.085, right=0.995, top=0.9, bottom=0.17, wspace=0.28)
fig.savefig(os.path.join(FIG, "exp4_linalg.pdf")); fig.savefig(os.path.join(FIG, "exp4_linalg.png"), dpi=130)
print("done")
