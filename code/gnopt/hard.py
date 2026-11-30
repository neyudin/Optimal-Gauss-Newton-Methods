"""Hard instances used in the lower-bound constructions (Section 5 and Appendix C of the paper).

All functions are C^{1,1}, piecewise quadratic in every coordinate pair, and are built from
the scalar blocks Phi (saturating ramp), Psi (gate), s (one-sided Huber) and a (odd ramp).
"""
import numpy as np

# ---------------------------------------------------------------- scalar blocks
def Phi(t):
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    m1 = t <= -2
    m2 = (t > -2) & (t <= -1)
    m3 = (t > -1) & (t <= 1)
    m4 = (t > 1) & (t <= 2)
    m5 = t > 2
    out[m1] = 0.0
    out[m2] = 0.5 * (t[m2] + 2) ** 2
    out[m3] = 1.5 + t[m3]
    out[m4] = 3.0 - 0.5 * (2 - t[m4]) ** 2
    out[m5] = 3.0
    return out

def dPhi(t):
    t = np.asarray(t, dtype=float)
    return np.clip(2.0 - np.abs(t), 0.0, 1.0)

def Psi(t):
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    m2 = (t > 0) & (t <= 0.5)
    m3 = (t > 0.5) & (t <= 1)
    out[m2] = 2 * t[m2] ** 2
    out[m3] = 1 - 2 * (1 - t[m3]) ** 2
    out[t > 1] = 1.0
    return out

def dPsi(t):
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    m2 = (t > 0) & (t <= 0.5)
    m3 = (t > 0.5) & (t <= 1)
    out[m2] = 4 * t[m2]
    out[m3] = 4 * (1 - t[m3])
    return out

def s_fun(t):
    t = np.asarray(t, dtype=float)
    return np.where(t <= 0, 0.0, np.where(t <= 1, 0.5 * t ** 2, t - 0.5))

def ds_fun(t):
    return np.clip(np.asarray(t, dtype=float), 0.0, 1.0)

def a_fun(u):
    u = np.asarray(u, dtype=float)
    return np.where(np.abs(u) <= 1, 0.5 * u * np.abs(u), np.sign(u) * (np.abs(u) - 0.5))

def da_fun(u):
    return np.minimum(np.abs(np.asarray(u, dtype=float)), 1.0)

# ---------------------------------------------------------------- saturating chain c_T
def chain(x):
    """c_T(x) = - sum_i [Psi(x_{i-1}) Phi(x_i) - Psi(-x_{i-1}) Phi(-x_i)],  x_0 := 1."""
    x = np.asarray(x, dtype=float)
    xp = np.concatenate(([1.0], x[:-1]))
    return -np.sum(Psi(xp) * Phi(x) - Psi(-xp) * Phi(-x))

def chain_grad(x):
    x = np.asarray(x, dtype=float)
    T = x.size
    xp = np.concatenate(([1.0], x[:-1]))
    g = -(Psi(xp) * dPhi(x) + Psi(-xp) * dPhi(-x))
    if T > 1:
        g[:-1] += -(dPsi(x[:-1]) * Phi(x[1:]) + dPsi(-x[:-1]) * Phi(-x[1:]))
    return g

# ---------------------------------------------------------------- chain with an elbow e_T
K_ELBOW = 2.0

def elbow(u, v):
    b = v + 1.0
    return -K_ELBOW * (b - s_fun(b - a_fun(u)))

def elbow_grad(u, v):
    b = v + 1.0
    sp = ds_fun(b - a_fun(u))
    return -K_ELBOW * sp * da_fun(u), -K_ELBOW * (1.0 - sp)

def echain(x):
    """e_T(x) = c_{T-1}(x_1..x_{T-1}) + elbow(x_{T-1}, x_T),  T >= 2."""
    x = np.asarray(x, dtype=float)
    return chain(x[:-1]) + float(elbow(x[-2], x[-1]))

def echain_grad(x):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    g[:-1] = chain_grad(x[:-1])
    gu, gv = elbow_grad(x[-2], x[-1])
    g[-2] += gu
    g[-1] += gv
    return g

HESS_BOUND = 17.0   # Lipschitz constant of the gradients of c_T and e_T (Lemma in Appendix C)

# ---------------------------------------------------------------- scaled instances (m = 1)
class ScalarSystem:
    """A system with one equation F(x) = 0, F: R^n -> R, given by value and gradient."""
    def __init__(self, fun, grad, n, x0=None, info=None):
        self.fun, self.grad, self.n, self.m = fun, grad, n, 1
        self.x0 = np.zeros(n) if x0 is None else x0
        self.info = info or {}
    def F(self, x):
        return np.array([self.fun(x)])
    def J(self, x):
        return self.grad(x)[None, :]

def nondegenerate_instance(T, L=1.0, mu=1.0):
    """F(x) = A * (e_T(x/B) + 3T), ||grad F|| >= sqrt(mu) everywhere, Lip(grad F) <= L,
    F(0) = A (3T - 5/2), F >= A on {x_T = 0}.  A = 17 mu / L, B = 17 sqrt(mu) / L."""
    A = HESS_BOUND * mu / L
    B = HESS_BOUND * np.sqrt(mu) / L
    fun = lambda x: A * (echain(x / B) + 3.0 * T)
    grad = lambda x: (A / B) * echain_grad(x / B)
    return ScalarSystem(fun, grad, T, info=dict(A=A, B=B, T=T, L=L, mu=mu, f0=A * (3 * T - 2.5)))

def stationarity_instance(T, L=1.0, eps=1.0):
    """F(x) = A * (c_T(x/B) + 3T) >= 0, Lip(grad F) <= L, ||grad F|| >= 4 eps on {x_T = 0},
    F(0) - inf F = A (3T - 3/2).  A = 272 eps^2 / L, B = 68 eps / L  (Theorem on stationarity)."""
    B = 4.0 * HESS_BOUND * eps / L
    A = 4.0 * eps * B
    fun = lambda x: A * (chain(x / B) + 3.0 * T)
    grad = lambda x: (A / B) * chain_grad(x / B)
    return ScalarSystem(fun, grad, T, info=dict(A=A, B=B, T=T, L=L, eps=eps, gap=A * (3 * T - 1.5)))
