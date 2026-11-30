"""Convex composite problems  min_x h(F(x))  with a convex 1-Lipschitz merit h whose linearised
model minorises f (Assumption C of the paper): prox-linear method, accelerated Gauss-Newton
(similar-triangles scheme with models) and its level restarts."""
import numpy as np
from scipy.optimize import nnls, brentq
from .kernels import DenseFactor
from .methods import History


class NormMerit:
    """h(u) = ||u||_2."""
    def value(self, u):
        return float(np.linalg.norm(u))

    def prox_lin(self, J, b, alpha):
        """argmin_d alpha ||b + J d|| + ||d||^2 / 2."""
        fac = DenseFactor(J, b)
        lam, _ = fac.norm_shift(1.0 / alpha)
        return fac.step(lam)


class PosPartMerit:
    """h(u) = ||max(u, 0)||_2: residual of the inequality system F(x) <= 0."""
    def value(self, u):
        return float(np.linalg.norm(np.maximum(u, 0.0)))

    def prox_lin(self, J, b, alpha):
        """argmin_d alpha ||(b + J d)_+|| + ||d||^2 / 2 through the dual
        max { <lam, b> - ||J^T lam||^2 / 2 : lam >= 0, ||lam|| <= alpha },  d = -J^T lam."""
        m, n = J.shape
        if m == 1:
            K = float(J[0] @ J[0])
            lam = alpha if K == 0.0 and b[0] > 0 else (0.0 if K == 0.0 else min(alpha, max(0.0, b[0] / K)))
            return -lam * J[0]
        if np.all(b <= 0):
            return np.zeros(n)
        scale = max(np.linalg.norm(J, 2) ** 2, 1e-300)

        def lam_of(nu):
            A = np.vstack([J.T, np.sqrt(nu) * np.eye(m)])
            y = np.concatenate([np.zeros(n), b / np.sqrt(nu)])
            return nnls(A, y, maxiter=50 * (m + n))[0]

        nu_lo = 1e-13 * scale
        lam = lam_of(nu_lo)
        if np.linalg.norm(lam) > alpha:
            nu_hi = max(np.linalg.norm(np.maximum(b, 0.0)) / alpha, nu_lo * 10)   # ||lam(nu)|| <= ||b_+|| / nu
            g = lambda t: np.linalg.norm(lam_of(np.exp(t))) - alpha
            t = brentq(g, np.log(nu_lo), np.log(nu_hi) + 1e-9, xtol=1e-14, rtol=1e-14, maxiter=200)
            lam = lam_of(np.exp(t))
            lam *= alpha / np.linalg.norm(lam)
        return -(J.T @ lam)


def prox_linear(prob, merit, x0, L0=1.0, L_fixed=None, tol=1e-12, max_iter=10000, fstar=0.0):
    """Gauss-Newton (prox-linear) method for h(F(x)) with backtracking on L."""
    x = np.array(x0, dtype=float)
    r = prob.F(x); f = merit.value(r)
    L = L0 if L_fixed is None else L_fixed
    H = History(); n_lin = n_res = 0
    H.add(k=0, f=f, n_lin=0, n_res=0, L=L)
    for k in range(1, max_iter + 1):
        if f - fstar <= tol:
            break
        Jx = prob.J(x); n_lin += 1
        M = L
        while True:
            d = merit.prox_lin(Jx, r, 1.0 / M)
            xt = x + d; rt = prob.F(xt); ft = merit.value(rt); n_res += 1
            if L_fixed is not None or ft <= merit.value(r + Jx @ d) + 0.5 * M * (d @ d) + 1e-15 * max(f, 1.0):
                break
            M *= 2.0
        n_res -= 1
        x, r, f = xt, rt, ft
        if L_fixed is None:
            L = M / 2.0
        H.add(k=k, f=f, n_lin=n_lin, n_res=n_res, L=M)
    H.x = x
    return H


def accelerated_gn(prob, merit, x0, L0=1.0, L_fixed=None, tol=1e-12, max_iter=10000, fstar=0.0,
                   restart=None, H=None, counters=None, k0=0):
    """Algorithm 3 (accelerated Gauss-Newton).  restart = 'level' gives Algorithm 4: a new stage
    starts as soon as f - fstar has been halved with respect to the beginning of the stage."""
    x = np.array(x0, dtype=float)
    u = x.copy()
    fx = merit.value(prob.F(x))
    L = L0 if L_fixed is None else L_fixed
    if H is None:
        H = History()
        H.add(k=0, f=fx, n_lin=0, n_res=0, L=L, stage=0)
    n_lin, n_res = counters if counters is not None else (0, 0)
    A = 0.0
    stage, f_stage = 0, fx
    for k in range(k0 + 1, max_iter + 1):
        if fx - fstar <= tol:
            break
        M = L
        while True:
            alpha = (1.0 + np.sqrt(1.0 + 4.0 * M * A)) / (2.0 * M)
            A1 = A + alpha
            y = (alpha * u + A * x) / A1
            ry = prob.F(y); Jy = prob.J(y); n_lin += 1
            b = ry + Jy @ (u - y)
            d = merit.prox_lin(Jy, b, alpha)
            u1 = u + d
            x1 = (alpha * u1 + A * x) / A1
            f1 = merit.value(prob.F(x1)); n_res += 1
            model = merit.value(ry + Jy @ (x1 - y)) + 0.5 * M * float((x1 - y) @ (x1 - y))
            if L_fixed is not None or f1 <= model + 1e-15 * max(fx, 1.0):
                break
            M *= 2.0
        x, u, A, fx = x1, u1, A1, f1
        if L_fixed is None:
            L = M / 2.0
        H.add(k=k, f=fx, n_lin=n_lin, n_res=n_res, L=M, stage=stage)
        if restart == "level" and fx - fstar <= 0.5 * (f_stage - fstar):
            stage += 1
            f_stage = fx
            u = x.copy()
            A = 0.0
    H.x = x
    return H


# ------------------------------------------------------------------ hard convex instance
def chebyshev_instance(k, kappa, L=1.0, delta=1.0):
    """One convex inequality q(x) - delta <= 0 with q(x) = sum_i lam_i (x_i - d_i)^2 / 2 in R^{k+1}:
    spectrum = extremal points of the degree-k Chebyshev polynomial on [L/kappa, L], weights such
    that every Krylov iterate of index j <= k has q >= q(0) / T_k((kappa+1)/(kappa-1))^2,
    and q(0) = 4 delta.  Returns a problem with F(x) = (q(x) - delta,), x0 = 0."""
    mu_q = L / kappa
    i = np.arange(k + 1)
    lam = 0.5 * (L + mu_q) - 0.5 * (L - mu_q) * np.cos(np.pi * i / k)       # increasing
    logw = np.empty(k + 1)
    for j in range(k + 1):
        diff = np.abs(lam[j] - np.delete(lam, j))
        logw[j] = -np.log(lam[j]) - np.sum(np.log(diff))
    w = np.exp(logw - logw.max())
    w *= 8.0 * delta / w.sum()                    # q(0) = sum w / 2 = 4 delta
    d = np.sqrt(w / lam)

    class P:
        pass
    p = P()
    p.n, p.m = k + 1, 1
    p.x0 = np.zeros(k + 1)
    p.lam, p.d, p.delta = lam, d, delta
    p.q = lambda x: 0.5 * float(np.sum(lam * (x - d) ** 2))
    p.F = lambda x: np.array([p.q(x) - delta])
    p.J = lambda x: (lam * (x - d))[None, :]
    p.info = dict(L=L, kappa=kappa, mu=2.0 * mu_q * delta, f0=3.0 * delta, k=k)
    return p
