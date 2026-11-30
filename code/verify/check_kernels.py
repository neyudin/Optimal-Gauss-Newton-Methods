"""Checks of the shifted solves, of the secular equation of the norm model, and of the Krylov projection."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.optimize import minimize
from gnopt.kernels import DenseFactor, KrylovFactor, golub_kahan

rng = np.random.default_rng(1)
ok = True
def report(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" | " + extra if extra else ""))

worst = dict(ts=0.0, fix=0.0, opt=0.0, kkt=0.0)
for rhs, beta, expected in (([1., 0.], 3., 2.), ([1., 0.], 0.5, 0.),
                            ([0., 1.], 3., 3.)):
    factor = DenseFactor(np.diag([1., 0.]), np.array(rhs))
    shift, _ = factor.norm_shift(beta)
    report(f"rank-one secular equation, r={rhs}, beta={beta}",
           np.isclose(shift, expected), f"shift {shift:g}, expected {expected:g}")
cases = 0
for (m, n) in [(3, 7), (7, 3), (5, 5), (12, 4), (4, 12), (1, 6), (6, 1)]:
    for trial in range(40):
        J = rng.normal(size=(m, n)) * rng.choice([0.1, 1.0, 10.0])
        if trial % 5 == 0 and min(m, n) > 1:              # rank-deficient case
            J[:, -1] = J[:, 0]
        r = rng.normal(size=m) * rng.choice([1e-3, 1.0, 1e3])
        fac = DenseFactor(J, r)
        lam = rng.uniform(0.01, 5.0)
        h = fac.step(lam)
        worst["ts"] = max(worst["ts"], np.linalg.norm((J.T @ J + lam * np.eye(n)) @ h + J.T @ r) / (np.linalg.norm(J.T @ r) + 1e-300))
        beta = rng.choice([1e-3, 0.3, 1.0, 30.0])
        lam_s, its = fac.norm_shift(beta)
        hs = fac.step(lam_s)
        rho = np.linalg.norm(r + J @ hs)
        worst["fix"] = max(worst["fix"], abs(lam_s - beta * rho) / (beta * np.linalg.norm(r)) if lam_s > 0 else 0.0)
        phi = lambda z: np.linalg.norm(r + J @ z) + 0.5 * beta * z @ z
        best = phi(hs)
        for start in (hs, np.zeros(n), rng.normal(size=n)):
            res = minimize(phi, start, method="BFGS", options=dict(gtol=1e-12, maxiter=500))
            worst["opt"] = max(worst["opt"], (best - res.fun) / max(abs(best), 1e-300))
        if lam_s == 0.0:        # undamped case: optimality needs beta * ||(J J^T)^+ r|| <= 1 and r in range(J)
            u = np.linalg.pinv(J @ J.T) @ r
            worst["kkt"] = max(worst["kkt"], max(beta * np.linalg.norm(u) - 1.0, 0.0) + rho / np.linalg.norm(r))
        cases += 1
report("three-squares step solves (J^T J + lam I) h = -J^T r", worst["ts"] < 1e-9, f"max rel. residual {worst['ts']:.1e}")
report("norm step: lam* = beta ||r + J h(lam*)||", worst["fix"] < 1e-9, f"max rel. defect {worst['fix']:.1e}")
report("norm step is the global minimizer of the norm model (vs BFGS from 3 starts)", worst["opt"] < 1e-7, f"max rel. improvement found {worst['opt']:.1e} over {cases} cases")
report("undamped case detected only when beta ||(JJ^T)^+ r|| <= 1 and r in range(J)", worst["kkt"] < 1e-8, f"{worst['kkt']:.1e}")

# concavity of theta(lam) = omega(lam)^{-1/2}
viol = 0
for _ in range(200):
    J = rng.normal(size=(6, 9)); r = rng.normal(size=6); fac = DenseFactor(J, r)
    lams = np.sort(rng.uniform(1e-3, 20, size=3))
    th = [fac._omega(l)[0] ** -0.5 for l in lams]
    t = (lams[1] - lams[0]) / (lams[2] - lams[0])
    if th[1] < (1 - t) * th[0] + t * th[2] - 1e-12: viol += 1
report("theta(lam) = omega(lam)^{-1/2} is concave", viol == 0)

# Krylov projection: one Krylov space for all shifts
probe = np.diag([1., 2., 3., 4.])
rhs = np.ones(4)
for matrix_scale, rhs_scale in ((1., 1.), (1e-16, 1e6), (1e6, 1e-16)):
    counts = [0, 0]
    def counted(v):
        counts[0] += 1
        return matrix_scale * (probe @ v)
    def counted_t(u):
        counts[1] += 1
        return matrix_scale * (probe.T @ u)
    basis, alpha, _ = golub_kahan(counted, counted_t, rhs_scale * rhs, 3)
    report(f"three Golub-Kahan steps, J scale {matrix_scale:g}, r scale {rhs_scale:g}",
           counts == [3, 3] and alpha.size == 3 and
           np.allclose(basis.T @ basis, np.eye(3)), f"product counts {counts}")
for r0, k0 in ((rhs, 0), (0 * rhs, 3)):
    fac0 = KrylovFactor(lambda v: probe @ v, lambda u: probe.T @ u, r0, k0)
    report(f"empty Krylov space for k={k0}, residual norm {np.linalg.norm(r0):g}",
           fac0.k == 0 and np.array_equal(fac0.step(1.), np.zeros(4)))
m, n = 60, 40
J = rng.normal(size=(m, n)) @ np.diag(np.logspace(0, -3, n)); r = rng.normal(size=m)
exact = DenseFactor(J, r)
errs = []
for k in (5, 10, 20, 40):
    kf = KrylovFactor(lambda v: J @ v, lambda u: J.T @ u, r, k)
    e = max(np.linalg.norm(kf.step(l) - exact.step(l)) / np.linalg.norm(exact.step(l)) for l in (1e-4, 1e-2, 1.0))
    errs.append(e)
report("Krylov projection converges for all shifts at once", errs[-1] < 1e-8 and errs[0] > errs[-1], "errors k=5,10,20,40: " + ", ".join(f"{e:.1e}" for e in errs))
kf = KrylovFactor(lambda v: J @ v, lambda u: J.T @ u, r, 40)
l1, _ = kf.norm_shift(0.7); l2, _ = exact.norm_shift(0.7)
report("projected secular equation reproduces the exact norm shift", abs(l1 - l2) < 1e-8 * l2, f"{l1:.12f} vs {l2:.12f}")

# number of Newton iterations of the secular equation (reported in Section 7 of the paper)
its = []
rng2 = np.random.default_rng(0)
for trial in range(400):
    m, n = rng2.integers(2, 40), rng2.integers(2, 40)
    J = rng2.normal(size=(m, n)) * 10 ** rng2.uniform(-2, 2); r = rng2.normal(size=m) * 10 ** rng2.uniform(-3, 3)
    fac = DenseFactor(J, r)
    for beta in 10.0 ** rng2.uniform(-4, 4, size=5):
        lam, it = fac.norm_shift(beta)
        if lam > 0:
            its.append(it)
its = np.array(its)
report("secular equation: Newton iterations for relative tolerance 1e-13", its.max() <= 10,
       f"median {int(np.median(its))}, max {int(its.max())} over {its.size} cases")
print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
