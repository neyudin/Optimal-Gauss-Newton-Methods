"""Checks of the complexity statements on concrete instances: iteration counts of Corollary 11 and of
Theorem 12 (positive floor), and the linear-algebra Propositions 30-32 (inexact steps, inner complexity,
sketched preconditioner).  Numerical checks on instances, not proofs."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from gnopt import methods, hard

rng = np.random.default_rng(5)
ok = True
def report(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" | " + extra if extra else ""))

def first_index(f, level):
    idx = np.nonzero(f <= level)[0]
    return int(idx[0]) if idx.size else None

# ------------------------------------------------------------------ 1. Corollary 11 on nondegenerate instances
class Scalar:                                   # Example 1 of the paper: L = 6, mu = 9/16
    n = m = 1
    def F(self, x):
        t = x[0] + 1.0
        return np.array([t + 2 * t / (1 + t * t)])
    def J(self, x):
        t = x[0] + 1.0
        return np.array([[1 + 2 * (1 - t * t) / (1 + t * t) ** 2]])

cases = [("scalar example", Scalar(), np.zeros(1), 6.0, 9.0 / 16.0)]
for T in (4, 12):
    inst = hard.nondegenerate_instance(T, L=1.0, mu=1.0)
    cases.append((f"chain T={T}", inst, inst.x0, 1.0, 1.0))
worst = 0.0
for name, P, x0, L, mu in cases:
    f0 = float(np.linalg.norm(P.F(x0)))
    eps = 1e-9 * mu / L
    ell = np.log2(mu / (L * eps))
    bounds = {"norm": 2 * L * f0 / mu + np.log2(ell) + 2,                 # Assumption 3 (uniform nondegeneracy)
              "three_squares": 4 * L * f0 / mu + np.log2(ell) + 5}
    for model, bound in bounds.items():
        H = methods.gauss_newton(P, x0, model, L_fixed=L, tol=eps, max_iter=100000)
        N = first_index(H.col("f"), eps)
        worst = max(worst, N / bound)
report("Corollary 11: iterations of Algorithms 1 and 2 with M = L within the stated counts", worst <= 1.0,
       f"max ratio actual/bound {worst:.3f}")

# ------------------------------------------------------------------ 2. Theorem 12 (positive floor)
class Floor:
    """F(x) = (F_1(x), c): Polyak-Lojasiewicz inequality with the constant of F_1 and floor c."""
    def __init__(self, inst, c):
        self.inst, self.c, self.n, self.m = inst, c, inst.n, 2
    def F(self, x):
        return np.array([self.inst.fun(x), self.c])
    def J(self, x):
        return np.vstack([self.inst.grad(x), np.zeros(self.n)])

worst = 0.0
for T, c in ((4, 0.5), (4, 20.0), (8, 5.0), (8, 400.0)):
    L = mu = 1.0
    inst = hard.nondegenerate_instance(T, L=L, mu=mu)
    P = Floor(inst, c)
    f0 = float(np.linalg.norm(P.F(inst.x0))); gap = f0 - c
    eps = 1e-6
    b1 = 36 * L * gap / mu + (18 + 32 * L * c / mu) * max(np.log(max(c, mu / L) / eps), 0.0)
    b2 = (2 + 16 * L * f0 / mu) * np.log(gap / eps)
    for model in ("norm", "three_squares"):
        H = methods.gauss_newton(P, inst.x0, model, L_fixed=L, tol=0.0, max_iter=400000,
                                 stop=lambda row: row["f"] - c <= eps)
        N = first_index(H.col("f") - c, eps)
        worst = max(worst, N / min(b1, b2))
report("Theorem 12: iterations with a positive floor within both stated counts", worst <= 1.0,
       f"max ratio actual/bound {worst:.3f}")

# ------------------------------------------------------------------ 3. Proposition 30: the computable test gives 2/3
worst = np.inf
for trial in range(200):
    m, n = rng.integers(3, 30), rng.integers(3, 30)
    J = rng.normal(size=(m, n)) * 10 ** rng.uniform(-1, 1); r = rng.normal(size=m); f = np.linalg.norm(r)
    M = 10 ** rng.uniform(-2, 2)
    Hs = J.T @ J / f + M * np.eye(n); g = J.T @ r / f
    hstar = -np.linalg.solve(Hs, g)
    Q = lambda h: 0.5 * h @ Hs @ h + g @ h
    h = np.zeros(n); res = -g.copy(); p = res.copy()
    for it in range(4 * n):                                    # conjugate gradients
        Hp = Hs @ p; a = (res @ res) / (p @ Hp)
        h = h + a * p; new = res - a * Hp
        if np.linalg.norm(Hs @ h + g) ** 2 <= M * (Q(np.zeros(n)) - Q(h)):
            worst = min(worst, (Q(np.zeros(n)) - Q(h)) / (Q(np.zeros(n)) - Q(hstar)))
            break
        p = new + (new @ new) / (res @ res) * p; res = new
report("Proposition 30: steps passing the test achieve at least 2/3 of the model decrease", worst >= 2.0 / 3.0 - 1e-9,
       f"min fraction {worst:.4f}")

# ------------------------------------------------------------------ 4. Proposition 31 (ii): inner lower bound
import mpmath as mp
mp.mp.dps = 80
worst = 0.0
for kappa in (8.0, 40.0, 200.0, 2000.0):
    M, f = 0.7, 1.3
    k = int(np.floor(np.sqrt(kappa / 8.0)))
    a, b = 2 * M, kappa * M
    lam = [mp.mpf(a + b) / 2 - mp.mpf(b - a) / 2 * mp.cos(mp.pi * i / k) for i in range(k + 1)]
    w = []
    for i in range(k + 1):
        prod = mp.mpf(1)
        for j in range(k + 1):
            if j != i:
                prod *= abs(lam[i] - lam[j])
        w.append(1 / (lam[i] * prod))
    xbar = [mp.sqrt(2 * w[i] / lam[i]) for i in range(k + 1)]          # scale is irrelevant for the ratio
    # Q(h) - min Q = q(-h),  q(x) = sum lam_i (x_i - xbar_i)^2 / 2; best Krylov iterates = conjugate gradients on q from 0
    x = [mp.mpf(0)] * (k + 1)
    g = [lam[i] * (x[i] - xbar[i]) for i in range(k + 1)]
    p = [-v for v in g]
    q0 = sum(lam[i] * xbar[i] ** 2 for i in range(k + 1)) / 2
    for j in range(1, k + 1):
        Ap = [lam[i] * p[i] for i in range(k + 1)]
        gg = sum(v * v for v in g)
        al = gg / sum(p[i] * Ap[i] for i in range(k + 1))
        x = [x[i] + al * p[i] for i in range(k + 1)]
        g2 = [g[i] + al * Ap[i] for i in range(k + 1)]
        p = [-g2[i] + sum(v * v for v in g2) / gg * p[i] for i in range(k + 1)]
        g = g2
        qj = sum(lam[i] * (x[i] - xbar[i]) ** 2 for i in range(k + 1)) / 2
        worst = max(worst, float(1 - qj / q0))                          # fraction of the decrease after j <= k steps
report("Proposition 31 (ii): at most 16/25 of the model decrease within sqrt(kappa/8) Krylov steps", worst <= 16.0 / 25.0 + 1e-12,
       f"max fraction {worst:.4f}")

# ------------------------------------------------------------------ 5. Proposition 32: preconditioner for all shifts
worst_lo, worst_hi = np.inf, 0.0
for trial in range(20):
    m, n = 3000, 40
    J = rng.normal(size=(m, n)) * np.logspace(0, -4, n)
    rows = 12 * n
    bucket = rng.integers(0, rows, size=m); sign = rng.choice([-1.0, 1.0], size=m)
    SJ = np.zeros((rows, n)); np.add.at(SJ, bucket, J * sign[:, None])
    Qj, Rj = np.linalg.qr(J)                                            # eta from the generalized singular values
    sv = np.linalg.svd(SJ @ np.linalg.inv(Rj), compute_uv=False)
    eta = max(sv[0] ** 2 - 1, 1 - sv[-1] ** 2)
    _, sR, VRt = np.linalg.svd(SJ, full_matrices=False)
    for lam in (0.0 + 1e-12, 1e-6, 1e-2, 1.0):
        Pm = VRt.T / np.sqrt(sR ** 2 + lam)
        ev = np.linalg.eigvalsh(Pm.T @ (J.T @ J + lam * np.eye(n)) @ Pm)
        worst_lo = min(worst_lo, ev[0] * (1 + eta)); worst_hi = max(worst_hi, ev[-1] * (1 - eta))
report("Proposition 32: eigenvalues of the preconditioned matrix in [1/(1+eta), 1/(1-eta)] for all shifts",
       worst_lo >= 1 - 1e-8 and worst_hi <= 1 + 1e-8, f"min ev*(1+eta) {worst_lo:.6f}, max ev*(1-eta) {worst_hi:.6f}")
print("ALL PASSED" if ok else "SOME CHECKS FAILED")
