"""Gauss-Newton-type methods studied in the paper and the baselines used in the experiments.

Every solver takes a problem object with methods F(x) -> r (shape (m,)) and J(x) -> (m, n) array,
and returns a History with per-iteration records.  Oracle accounting:
  n_lin : number of linearizations (F and F' at the same point),
  n_res : number of additional residual-only evaluations (trial points of the backtracking).
"""
import time
import numpy as np
from .kernels import DenseFactor, KrylovFactor


class History:
    def __init__(self):
        self.rows = []
        self.t0 = time.perf_counter()

    def add(self, **kw):
        kw["time"] = time.perf_counter() - self.t0
        self.rows.append(kw)

    def col(self, key):
        return np.array([row.get(key, np.nan) for row in self.rows], dtype=float)


def _norm(v):
    return float(np.linalg.norm(v))


# ------------------------------------------------------------------ Algorithms 1 and 2
def gauss_newton(prob, x0, model="three_squares", L0=1.0, L_fixed=None, tol=1e-12, max_iter=10000,
                 max_lin=None, stop=None, krylov=None, L_min=1e-12):
    """Algorithm 1 (model='three_squares') and Algorithm 2 (model='norm') with the backtracking
    rule of Nesterov's scheme (2.22): accept the first M = 2^i L_k for which
    f(T) <= model value, then set L_{k+1} = M / 2.  With L_fixed the constant M = L_fixed is used.
    krylov = k uses a k-step Golub-Kahan projection instead of a dense factorization."""
    x = np.array(x0, dtype=float)
    r = prob.F(x)
    f = _norm(r)
    L = L0 if L_fixed is None else L_fixed
    H = History()
    n_lin, n_res = 0, 0
    H.add(k=0, f=f, n_lin=0, n_res=0, L=L, lam=np.nan, step=np.nan, gmap=np.nan)
    for k in range(1, max_iter + 1):
        if f <= tol or (max_lin is not None and n_lin >= max_lin):
            break
        Jx = prob.J(x)
        n_lin += 1
        if krylov is None:
            fac = DenseFactor(Jx, r)
        else:
            fac = KrylovFactor(lambda v: Jx @ v, lambda u: Jx.T @ u, r, krylov)
        M = L
        while True:
            if model == "three_squares":
                lam = M * f
                h = fac.step(lam)
                rho = fac.lin_res(lam)
                hn = _norm(h)
                bound = 0.5 * f + rho * rho / (2.0 * f) + 0.5 * M * hn * hn
            else:
                lam, _ = fac.norm_shift(M)
                h = fac.step(lam)
                rho = fac.lin_res(lam)
                hn = _norm(h)
                bound = rho + 0.5 * M * hn * hn
            xt = x + h
            rt = prob.F(xt)
            ft = _norm(rt)
            n_res += 1
            if L_fixed is not None or ft <= bound * (1 + 1e-12) + 1e-300:
                break
            M *= 2.0
            if M > 1e60:
                raise RuntimeError("backtracking failed")
        n_res -= 1                                  # the accepted point is the next linearization point
        x, r, f = xt, rt, ft
        if L_fixed is None:
            L = max(M / 2.0, L_min)
        H.add(k=k, f=f, n_lin=n_lin, n_res=n_res, L=M, lam=lam, step=hn, gmap=M * hn)
        if stop is not None and stop(H.rows[-1]):
            break
    H.x = x
    return H


# ------------------------------------------------------------------ baselines
def levenberg_marquardt(prob, x0, tau=1e-3, tol=1e-12, max_iter=10000, max_lin=None):
    """Classical Levenberg-Marquardt with the gain-ratio update of Nielsen (Madsen et al.)."""
    x = np.array(x0, dtype=float)
    r = prob.F(x); f = _norm(r)
    H = History(); n_lin = n_res = 0
    H.add(k=0, f=f, n_lin=0, n_res=0)
    Jx = prob.J(x); n_lin += 1
    lam = tau * np.max(np.sum(Jx * Jx, axis=0)); nu = 2.0
    fac = DenseFactor(Jx, r)
    for k in range(1, max_iter + 1):
        if f <= tol or (max_lin is not None and n_lin >= max_lin):
            break
        h = fac.step(lam)
        rho_lin = fac.lin_res(lam)
        xt = x + h; rt = prob.F(xt); ft = _norm(rt); n_res += 1
        pred = f * f - rho_lin ** 2 - lam * (h @ h)
        gain = (f * f - ft * ft) / pred if pred > 0 else -1.0
        if gain > 0:
            x, r, f = xt, rt, ft
            lam *= max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3); nu = 2.0
            n_res -= 1
            if f > tol:
                Jx = prob.J(x); n_lin += 1
                fac = DenseFactor(Jx, r)
        else:
            lam *= nu; nu *= 2.0
            if lam > 1e80:
                break
        H.add(k=k, f=f, n_lin=n_lin, n_res=n_res, lam=lam)
    H.x = x
    return H


def damped_gauss_newton(prob, x0, tol=1e-12, max_iter=10000, max_lin=None, c1=1e-4):
    """Undamped (minimum-norm) Gauss-Newton direction with Armijo backtracking on f_2 = ||F||^2 / 2."""
    x = np.array(x0, dtype=float)
    r = prob.F(x); f = _norm(r)
    H = History(); n_lin = n_res = 0
    H.add(k=0, f=f, n_lin=0, n_res=0)
    for k in range(1, max_iter + 1):
        if f <= tol or (max_lin is not None and n_lin >= max_lin):
            break
        Jx = prob.J(x); n_lin += 1
        fac = DenseFactor(Jx, r)
        h = fac.step(0.0)
        slope = float((Jx.T @ r) @ h)
        t = 1.0
        while True:
            xt = x + t * h; rt = prob.F(xt); ft = _norm(rt); n_res += 1
            if 0.5 * ft * ft <= 0.5 * f * f + c1 * t * slope or t < 1e-20:
                break
            t *= 0.5
        n_res -= 1
        x, r, f = xt, rt, ft
        H.add(k=k, f=f, n_lin=n_lin, n_res=n_res, lam=t)
        if t < 1e-20:
            break
    H.x = x
    return H


def gradient_method(prob, x0, tol=1e-12, max_iter=100000, max_lin=None, t0=1.0, c1=1e-4):
    """Gradient method on f_2 = ||F||^2 / 2 with Armijo backtracking and step doubling."""
    x = np.array(x0, dtype=float)
    r = prob.F(x); f = _norm(r)
    H = History(); n_lin = n_res = 0
    H.add(k=0, f=f, n_lin=0, n_res=0)
    t = t0
    for k in range(1, max_iter + 1):
        if f <= tol or (max_lin is not None and n_lin >= max_lin):
            break
        g = prob.J(x).T @ r; n_lin += 1
        gg = float(g @ g)
        if gg == 0.0:
            break
        t *= 2.0
        while True:
            xt = x - t * g; rt = prob.F(xt); ft = _norm(rt); n_res += 1
            if 0.5 * ft * ft <= 0.5 * f * f - c1 * t * gg or t < 1e-30:
                break
            t *= 0.5
        n_res -= 1
        x, r, f = xt, rt, ft
        H.add(k=k, f=f, n_lin=n_lin, n_res=n_res, lam=t)
    H.x = x
    return H
