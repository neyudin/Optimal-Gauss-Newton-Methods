"""Numerical checks of the one-step inequalities of Theorems 2, 4 and 6 (upper bounds) and of the
relations between the stationarity measures (Lemma A.4)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from gnopt.kernels import DenseFactor

rng = np.random.default_rng(5)
ok = True
def report(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" | " + extra if extra else ""))

def steps(F, J, x, beta):
    r = F(x); Jx = J(x); f = np.linalg.norm(r); fac = DenseFactor(Jx, r)
    h_ts = fac.step(beta * f)
    lam, _ = fac.norm_shift(beta); h_n = fac.step(lam)
    return f, np.linalg.norm(F(x + h_ts)), np.linalg.norm(F(x + h_n)), h_ts, h_n, r, Jx

# ---- family 1: F(x) = A x + e sin(B x) - b0, m <= n; uniform nondegeneracy with explicit constants
viol = dict(n1=0, n2=0, t1=0, t2=0, meas=0)
worst = dict(n1=-np.inf, n2=-np.inf, t1=-np.inf, t2=-np.inf)
tests = 0
for inst in range(30):
    m = rng.integers(1, 5); n = m + rng.integers(0, 4)
    A = rng.normal(size=(m, n)); B = rng.normal(size=(m, n)) * rng.choice([0.3, 1.0, 3.0]); e = rng.uniform(0.05, 0.4) * np.linalg.svd(A, compute_uv=False)[-1] / np.linalg.norm(B, 2)
    b0 = rng.normal(size=m) * rng.choice([0.1, 1.0, 10.0, 100.0])
    F = lambda x: A @ x + e * np.sin(B @ x) - b0
    J = lambda x: A + e * np.cos(B @ x)[:, None] * B
    rownorm = np.linalg.norm(B, axis=1)
    L = e * np.linalg.norm(B * rownorm[:, None], 2)          # ||J(x)-J(y)|| <= e ||diag(|B(x-y)|) B|| <= L ||x-y||
    sig = np.linalg.svd(A, compute_uv=False)[-1] - e * np.linalg.norm(B, 2)
    mu = sig ** 2
    M = np.linalg.norm(A, 2) + e * np.linalg.norm(B, 2)
    for _ in range(200):
        x = rng.normal(size=n) * rng.choice([0.1, 1.0, 10.0, 100.0])
        f, f_ts, f_n, h_ts, h_n, r, Jx = steps(F, J, x, L)
        tests += 1
        # norm model (Theorem 4, nondegenerate constants)
        bound = f - mu / (2 * L) if L * f >= mu else L * f * f / (2 * mu)
        worst["n1"] = max(worst["n1"], (f_n - bound) / f)
        # three squares: decrease and local quadratic bound
        worst["t1"] = max(worst["t1"], (mu * f / (2 * (L * f + mu)) - (f - f_ts)) / f)
        if L * f <= mu:
            worst["t2"] = max(worst["t2"], (f_ts - 1.5 * L * f * f / mu) / f)
        # measures: G_hat <= G <= ||grad f||,  G_hat >= ||grad f|| L f / (L f + M^2)
        g = np.linalg.norm(Jx.T @ r) / f; G = L * np.linalg.norm(h_n); Gh = L * np.linalg.norm(h_ts)
        if not (Gh <= G * (1 + 1e-9) and G <= g * (1 + 1e-9) and Gh >= g * L * f / (L * f + M * M) * (1 - 1e-9)):
            viol["meas"] += 1
report("norm GN under (ND): f+ <= f - mu/(2L) or f+ <= L f^2/(2 mu)", worst["n1"] <= 1e-10, f"max violation/f {worst['n1']:.2e} over {tests} points")
report("three squares under (ND): f - f+ >= mu f / (2 (L f + mu))", worst["t1"] <= 1e-10, f"max violation/f {worst['t1']:.2e}")
report("three squares under (ND): f+ <= 3 L f^2 / (2 mu) when L f <= mu", worst["t2"] <= 1e-10, f"max violation/f {worst['t2']:.2e}")
report("measures: G_hat <= G <= ||grad f|| and G_hat >= ||grad f|| L f/(L f + M^2)", viol["meas"] == 0)

# ---- family 2: m = 1, F = c + q(x), q = x^T D x / 2: least-squares PL with floor c, mu = lam_min c
w_n, w_t = -np.inf, -np.inf
for inst in range(40):
    n = rng.integers(1, 6); lam = np.exp(rng.uniform(np.log(1e-2), 0, size=n)); lam[0] = 1.0
    c = rng.choice([0.01, 1.0, 100.0]); L = lam.max(); mu = lam.min() * c
    F = lambda x: np.array([c + 0.5 * np.sum(lam * x * x)]); J = lambda x: (lam * x)[None, :]
    for _ in range(200):
        x = rng.normal(size=n) * rng.choice([1e-3, 0.1, 1.0, 10.0])
        f, f_ts, f_n, *_ = steps(F, J, x, L)
        a = f - c
        if a <= 1e-13 * f: continue
        w_n = max(w_n, ((f_n - c) - max(0.5, 1 - mu / (16 * L * f)) * a) / a)
        w_t = max(w_t, ((f_ts - c) - (1 - mu / (16 * L * f + 2 * mu)) * a) / a)
report("positive floor, norm GN: f+ - f* <= max{1/2, 1 - mu/(16 L f)} (f - f*)", w_n <= 1e-9, f"max violation {w_n:.2e}")
report("positive floor, three squares: f+ - f* <= (1 - mu/(16 L f + 2 mu)) (f - f*)", w_t <= 1e-9, f"max violation {w_t:.2e}")

# ---- family 3: PL but not (ND): F(x) = (G(x), 0) padded with a zero row (m > n allowed), G as in family 1 with m = n
w1, w2, w3 = -np.inf, -np.inf, -np.inf
for inst in range(20):
    n = rng.integers(1, 4)
    A = rng.normal(size=(n, n)) + 2 * np.eye(n); B = rng.normal(size=(n, n)); e = 0.2 * np.linalg.svd(A, compute_uv=False)[-1] / np.linalg.norm(B, 2)
    Q, _ = np.linalg.qr(rng.normal(size=(n + 2, n + 2)))
    P = Q[:, :n]                                   # isometric embedding R^n -> R^{n+2}
    F = lambda x: P @ (A @ x + e * np.sin(B @ x))
    J = lambda x: P @ (A + e * np.cos(B @ x)[:, None] * B)
    rownorm = np.linalg.norm(B, axis=1)
    L = e * np.linalg.norm(B * rownorm[:, None], 2)
    mu = (np.linalg.svd(A, compute_uv=False)[-1] - e * np.linalg.norm(B, 2)) ** 2      # ||J^T F|| >= sqrt(mu) ||F||
    for _ in range(200):
        x = rng.normal(size=n) * rng.choice([0.1, 1.0, 10.0, 100.0])
        f, f_ts, f_n, *_ = steps(F, J, x, L)
        bound = f - mu / (4 * L) if 2 * L * f >= mu else L * f * f / mu
        w1 = max(w1, (f_n - bound) / f)
        w2 = max(w2, (mu * f / (2 * (2 * L * f + mu)) - (f - f_ts)) / f)
        if L * f <= mu:
            w3 = max(w3, (f_ts - 1.75 * np.sqrt(L / mu) * f ** 1.5) / f)
report("norm GN under (PL): f+ <= f - mu/(4L) or f+ <= L f^2/mu", w1 <= 1e-10, f"max violation/f {w1:.2e}")
report("three squares under (PL): f - f+ >= mu f/(2(2 L f + mu))", w2 <= 1e-10, f"max violation/f {w2:.2e}")
report("three squares under (PL): f+ <= 1.75 sqrt(L/mu) f^{3/2} when L f <= mu", w3 <= 1e-10, f"max violation/f {w3:.2e}")
print("ALL PASSED" if ok else "SOME CHECKS FAILED")
