"""Numerical verification of the properties of the hard chains (Lemmas C.1-C.3 of the paper)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from gnopt import hard

rng = np.random.default_rng(0)
ok = True
def report(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" | " + extra if extra else ""))

def fd_grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x); e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g

def sample(T, kind):
    if kind == 0:
        return rng.normal(scale=2.0, size=T)
    if kind == 1:
        return rng.uniform(-4, 4, size=T)
    if kind == 2:   # near breakpoints
        return rng.choice([-2, -1, -0.5, 0, 0.5, 1, 2], size=T) + rng.normal(scale=1e-3, size=T)
    if kind == 3:   # staircase prefix
        j = rng.integers(0, T + 1)
        x = np.zeros(T); x[:j] = rng.uniform(1, 3, size=j) * rng.choice([-1, 1], size=j)
        if j < T: x[j] = rng.uniform(-3, 3)
        return x
    return rng.normal(scale=10.0, size=T)

# 1. gradients agree with finite differences
err = 0.0
for T in (2, 3, 7):
    for _ in range(200):
        x = sample(T, rng.integers(0, 5))
        err = max(err, np.max(np.abs(hard.chain_grad(x) - fd_grad(hard.chain, x))))
        err = max(err, np.max(np.abs(hard.echain_grad(x) - fd_grad(hard.echain, x))))
report("analytic gradients match central differences", err < 1e-5, f"max err {err:.2e}")

# 2. zero-chain property
viol = 0
for T in (3, 6, 12):
    for _ in range(2000):
        j = rng.integers(0, T)            # support in the first j coordinates
        x = np.zeros(T); x[:j] = sample(j, rng.integers(0, 5)) if j > 0 else []
        for g in (hard.chain_grad(x), hard.echain_grad(x)):
            if np.any(g[j + 1:] != 0.0): viol += 1
report("zero-chain: supp x in [j] => supp grad in [j+1]", viol == 0, f"violations {viol}")

# 3. gradient lower bounds
mn_e, mn_c = np.inf, np.inf
for T in (2, 3, 5, 10, 30):
    for _ in range(40000 // T):
        x = sample(T, rng.integers(0, 5))
        mn_e = min(mn_e, np.linalg.norm(hard.echain_grad(x)))
        x[-1] = rng.uniform(-1, 1)          # |x_T| <= 1
        mn_c = min(mn_c, np.linalg.norm(hard.chain_grad(x)))
report("||grad e_T|| >= 1 on R^T (random search)", mn_e >= 1 - 1e-12, f"min found {mn_e:.6f}")
report("||grad c_T|| >= 1 when |x_T| <= 1 (random search)", mn_c >= 1 - 1e-12, f"min found {mn_c:.6f}")
# adversarial local search for small gradient of e_T
from scipy.optimize import minimize
best = np.inf
for T in (2, 3, 4, 6):
    for _ in range(60):
        x0 = sample(T, rng.integers(0, 5))
        res = minimize(lambda z: np.linalg.norm(hard.echain_grad(z)) ** 2, x0, method="Nelder-Mead",
                       options=dict(maxiter=4000, xatol=1e-10, fatol=1e-14))
        best = min(best, np.sqrt(res.fun))
report("||grad e_T|| >= 1 (Nelder-Mead minimization of the norm)", best >= 1 - 1e-9, f"min found {best:.6f}")

# 4. Lipschitz constant of the gradient <= 17
mx = 0.0
for T in (2, 3, 5, 10, 30):
    for _ in range(20000 // T):
        x = sample(T, rng.integers(0, 5)); d = rng.normal(size=T); d *= 1e-4 / np.linalg.norm(d)
        for G in (hard.chain_grad, hard.echain_grad):
            mx = max(mx, np.linalg.norm(G(x + d) - G(x)) / np.linalg.norm(d))
report("Lipschitz ratio of gradients <= 17", mx <= 17.0 + 1e-6, f"max ratio {mx:.4f}")

# 5. values
T = 9
vals_ok = True
for _ in range(20000):
    x = sample(T, rng.integers(0, 5))
    c = hard.chain(x)
    vals_ok &= (-3 * T - 1e-12 <= c <= 3 * T + 1e-12)
    y = x.copy(); y[-1] = 0.0
    vals_ok &= hard.echain(y) >= -3 * (T - 1) - 2 - 1e-12
report("-3T <= c_T <= 3T and e_T >= -3(T-1)-2 on {x_T = 0}", vals_ok)
report("c_T(0) = -3/2, e_T(0) = -5/2, c_T(2,...,2) = -3T",
       abs(hard.chain(np.zeros(T)) + 1.5) < 1e-14 and abs(hard.echain(np.zeros(T)) + 2.5) < 1e-14
       and abs(hard.chain(2 * np.ones(T)) + 3 * T) < 1e-14)
# e_T is unbounded below along (u, v) = (t, t)
x = 2 * np.ones(T); x[-2] = 50.0; x[-1] = 50.0
report("e_T -> -infinity along x_{T-1} = x_T = t", hard.echain(x) < -3 * (T - 2) - 90)

# 6. scaled instances
inst = hard.nondegenerate_instance(8, L=3.0, mu=0.7)
mn = min(np.linalg.norm(inst.grad(sample(8, k % 5) * inst.info["B"])) for k in range(5000))
report("scaled nondegenerate instance: ||grad F|| >= sqrt(mu)", mn >= np.sqrt(0.7) - 1e-12, f"min {mn:.5f} vs {np.sqrt(0.7):.5f}")
mx = 0.0
for k in range(5000):
    x = sample(8, k % 5) * inst.info["B"]; d = rng.normal(size=8); d *= 1e-5 / np.linalg.norm(d)
    mx = max(mx, np.linalg.norm(inst.grad(x + d) - inst.grad(x)) / np.linalg.norm(d))
report("scaled nondegenerate instance: Lip(grad F) <= L", mx <= 3.0 + 1e-6, f"max ratio {mx:.4f}")

# 7. the instances of the two lower-bound theorems
from gnopt.kernels import DenseFactor
T, L, mu = 9, 2.5, 0.4
inst = hard.nondegenerate_instance(T, L=L, mu=mu)
A, B = inst.info["A"], inst.info["B"]
vals = []
for k in range(4000):
    x = sample(T, k % 5) * B; x[-1] = 0.0
    vals.append(inst.fun(x))
report("nondegenerate instance: F >= 17 mu / L on {x_T = 0} and F(0) = (17 mu / L)(3T - 5/2)",
       min(vals) >= 17 * mu / L - 1e-12 and abs(inst.fun(np.zeros(T)) - 17 * mu / L * (3 * T - 2.5)) < 1e-12,
       f"min {min(vals):.4f} vs {17 * mu / L:.4f}")
eps = 0.3
inst = hard.stationarity_instance(T, L=L, eps=eps)
B = inst.info["B"]
g_min = gh_min = gn_min = np.inf; lip = 0.0; fmin = np.inf
for k in range(4000):
    x = sample(T, k % 5) * B; x[-1] = 0.0
    F = inst.fun(x); g = inst.grad(x)
    fac = DenseFactor(g[None, :], np.array([F]))
    lam, _ = fac.norm_shift(L)
    g_min = min(g_min, np.linalg.norm(g) / eps)
    gh_min = min(gh_min, L * fac.step_norm(L * F) / eps)
    gn_min = min(gn_min, L * fac.step_norm(lam) / eps)
    y = sample(T, (k + 1) % 5) * B
    fmin = min(fmin, inst.fun(y))
    d = rng.normal(size=T); d *= 1e-5 / np.linalg.norm(d)
    lip = max(lip, np.linalg.norm(inst.grad(y + d) - inst.grad(y)) / np.linalg.norm(d))
report("stationarity instance on {x_T = 0}: ||grad f|| >= 4 eps, G_L >= 2 eps, G_hat_L >= 4 eps / 3",
       g_min >= 4 - 1e-9 and gn_min >= 2 - 1e-9 and gh_min >= 4.0 / 3 - 1e-9,
       f"min ratios {g_min:.3f}, {gn_min:.3f}, {gh_min:.3f}")
report("stationarity instance: F >= 0, Lip(grad F) <= L, gap = (816 eps^2 / L)(T - 1/2)",
       fmin >= -1e-12 and lip <= L + 1e-6 and abs(inst.info["gap"] - 816 * eps ** 2 / L * (T - 0.5)) < 1e-9,
       f"min F {fmin:.3f}, max ratio {lip:.4f}")
print("ALL PASSED" if ok else "SOME CHECKS FAILED")
