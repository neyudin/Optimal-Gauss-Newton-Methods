"""Checks for the convex part: hard quadratic (Chebyshev) lemma, prox-linear subproblems for the
positive-part merit, rates of the accelerated method."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.optimize import minimize
from gnopt import convex

rng = np.random.default_rng(3)
ok = True
def report(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" | " + extra if extra else ""))

# 1. Chebyshev lemma: the best Krylov iterate (conjugate gradients) after j <= k steps keeps
#    q(x_j) >= q(0) / T_k(xi)^2, xi = (kappa+1)/(kappa-1), with equality at j = k.
def cg_gaps(lam, d, steps):
    # minimize q(x) = sum lam_i (x_i - d_i)^2 / 2 from x = 0 with exact CG (extended precision)
    import mpmath as mp
    mp.mp.dps = 60
    A = [mp.mpf(float(v)) for v in lam]; dd = [mp.mpf(float(v)) for v in d]
    n = len(A)
    x = [mp.mpf(0)] * n
    g = [A[i] * (x[i] - dd[i]) for i in range(n)]
    p = [-v for v in g]
    out = [sum(A[i] * (x[i] - dd[i]) ** 2 for i in range(n)) / 2]
    for _ in range(steps):
        Ap = [A[i] * p[i] for i in range(n)]
        gg = sum(v * v for v in g)
        a = gg / sum(p[i] * Ap[i] for i in range(n))
        x = [x[i] + a * p[i] for i in range(n)]
        g2 = [g[i] + a * Ap[i] for i in range(n)]
        b = sum(v * v for v in g2) / gg
        p = [-g2[i] + b * p[i] for i in range(n)]
        g = g2
        out.append(sum(A[i] * (x[i] - dd[i]) ** 2 for i in range(n)) / 2)
    return [float(v) for v in out]

worst_low, worst_eq = np.inf, 0.0
for (k, kappa) in [(3, 10.0), (5, 50.0), (8, 100.0), (12, 1000.0), (20, 400.0)]:
    P = convex.chebyshev_instance(k, kappa)
    gaps = cg_gaps(P.lam, P.d, k)
    xi = (kappa + 1) / (kappa - 1)
    tau2 = 1.0 / np.cosh(k * np.arccosh(xi)) ** 2
    worst_low = min(worst_low, min(gaps[j] / gaps[0] / tau2 for j in range(k + 1)))
    worst_eq = max(worst_eq, abs(gaps[k] / gaps[0] / tau2 - 1.0))
report("Krylov iterates j <= k keep q(x_j) >= tau_k^2 q(x_0) on the Chebyshev instance", worst_low >= 1 - 1e-9, f"min ratio {worst_low:.12f}")
report("equality at j = k (CG attains the Chebyshev value)", worst_eq < 1e-8, f"max deviation {worst_eq:.1e}")

# 2. counting form used in Lemma (Chebyshev instance): k <= sqrt(kappa)/2, kappa >= 4  =>  T_k(xi) <= 5/3
worst = 0.0
for kappa in np.logspace(np.log10(4), 6, 2000):
    k = int(np.floor(0.5 * np.sqrt(kappa)))
    if k >= 1:
        xi = (kappa + 1) / (kappa - 1)
        worst = max(worst, np.cosh(k * np.arccosh(xi)))
report("k <= sqrt(kappa)/2 implies T_k((kappa+1)/(kappa-1)) <= 5/3 for kappa in [4, 1e6]", worst <= 5.0 / 3.0 + 1e-12, f"max {worst:.6f}")

# 3. prox-linear subproblem for the positive-part merit against a generic solver
merit = convex.PosPartMerit()
worst = 0.0
for trial in range(60):
    m, n = rng.integers(2, 6), rng.integers(2, 8)
    J = rng.normal(size=(m, n)); b = rng.normal(size=m) + rng.choice([-1.0, 0.0, 1.0]); alpha = rng.choice([0.05, 0.5, 5.0])
    d = merit.prox_lin(J, b, alpha)
    phi = lambda z: alpha * merit.value(b + J @ z) + 0.5 * z @ z
    best = min(minimize(phi, s, method="Nelder-Mead", options=dict(xatol=1e-11, fatol=1e-14, maxiter=20000)).fun
               for s in (d, np.zeros(n)))
    worst = max(worst, (phi(d) - best) / max(1.0, abs(best)))
report("positive-part prox-linear subproblem is solved to optimality", worst < 1e-8, f"max excess {worst:.1e}")

# 4. accelerated GN on a smooth convex instance (m = 1, h = positive part, F = q >= 0): rate 2 L R^2 / N^2
n = 200
lamq = np.linspace(1e-4, 1.0, n); xs = rng.normal(size=n)
class Q: pass
P = Q(); P.F = lambda x: np.array([0.5 * np.sum(lamq * (x - xs) ** 2)]); P.J = lambda x: (lamq * (x - xs))[None, :]
x0 = np.zeros(n); R2 = float(xs @ xs)
Hacc = convex.accelerated_gn(P, merit, x0, L_fixed=1.0, max_iter=300, tol=0.0)
Hpl = convex.prox_linear(P, merit, x0, L_fixed=1.0, max_iter=300, tol=0.0)
ka = Hacc.col("k")[1:]; fa = Hacc.col("f")[1:]
kp = Hpl.col("k")[1:]; fp = Hpl.col("f")[1:]
report("accelerated GN: f(x_N) - f* <= 2 L R^2 / (N+1)^2", np.all(fa <= 2 * R2 / (ka + 1) ** 2 + 1e-12), f"max f (N+1)^2/(2 L R^2) = {np.max(fa * (ka + 1) ** 2 / (2 * R2)):.3f}")
report("prox-linear GN: f(x_N) - f* <= L R^2 / (2 N)", np.all(fp <= R2 / (2 * kp) + 1e-12), f"max f 2N/(L R^2) = {np.max(fp * 2 * kp / R2):.3f}")

# 5. sharp problems (Theorem on sharp problems): one quadratic inequality f = (q - delta)_+ with
#    gamma^2 = 2 mu_q delta.  (i) one-step inequalities of the non-accelerated method with constant L;
#    (ii) number of linearizations of the level-restarted method; (iii) lower bound on the instance.
worst_i, worst_ii, worst_iii = -np.inf, 0.0, np.inf
for kappa in (16.0, 100.0, 900.0, 4900.0):
    k = int(np.floor(0.5 * np.sqrt(kappa)))
    P = convex.chebyshev_instance(k, kappa, L=1.0, delta=1.0)
    gam2 = P.info["mu"]; d0 = P.info["f0"]; L = 1.0
    H = convex.prox_linear(P, merit, P.x0, L_fixed=L, tol=1e-13, max_iter=200000)
    f = H.col("f")
    for a, b in zip(f[:-1], f[1:]):
        bound = a - gam2 / (2 * L) if a >= gam2 / L else L * a * a / (2 * gam2)
        worst_i = max(worst_i, (b - bound - 1e-13 * d0) / a)      # 1e-13 d0: rounding in q(x) - delta
    eps = 1e-9
    Hr = convex.accelerated_gn(P, merit, P.x0, L_fixed=L, tol=eps, max_iter=200000, restart="level")
    n_lin = int(Hr.rows[-1]["n_lin"])
    bound = (4 + 2 * np.sqrt(2)) * np.sqrt(L * d0 / gam2) + np.log2(np.log2(gam2 / (L * eps))) + 1
    worst_ii = max(worst_ii, n_lin / bound)
    for Hh in (H, Hr, convex.accelerated_gn(P, merit, P.x0, L_fixed=L, tol=1e-9, max_iter=20 * k + 50)):
        nl = Hh.col("n_lin"); ff = Hh.col("f")
        worst_iii = min(worst_iii, np.min(ff[nl <= k]) / d0)
report("sharp problems: one-step inequalities of the non-accelerated method", worst_i <= 1e-10, f"max violation/f {worst_i:.2e}")
report("sharp problems: linearizations of the restarted method within the bound", worst_ii <= 1.0, f"max ratio {worst_ii:.3f}")
report("sharp problems: f >= (11/75) delta_0 for all iterates with at most k linearizations", worst_iii >= 11.0 / 75.0 - 1e-12, f"min ratio {worst_iii:.4f}")
print("ALL PASSED" if ok else "SOME CHECKS FAILED")
