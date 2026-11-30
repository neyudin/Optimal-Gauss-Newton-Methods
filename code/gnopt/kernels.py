"""Linear-algebra kernels for Gauss-Newton-type subproblems.

Notation: r = F(x) in R^m, J = F'(x) in R^{m x n}.
  three-squares step:  h(lam) = argmin_h ||r + J h||^2 + lam ||h||^2 = -(J^T J + lam I)^{-1} J^T r,  lam = L ||r||
  norm step:           argmin_h ||r + J h|| + (beta/2) ||h||^2 = h(lam*),  lam* = beta ||r + J h(lam*)||
One factorization (thin SVD, or a partial Golub-Kahan bidiagonalization) serves every value of lam.
"""
import numpy as np
from scipy.linalg import svd


class DenseFactor:
    """Thin SVD of J together with the coordinates of r; all shifted solves cost O(min(m, n))."""

    def __init__(self, J, r):
        U, s, Vt = svd(J, full_matrices=False, check_finite=False)
        # Work in the numerical range of J. Its orthogonal complement also
        # contains left singular vectors with zero singular value in a square SVD.
        cutoff = 1e-13 * (s[0] if s.size else 0.0)
        active = s > cutoff
        U = U[:, active]
        self.s, self.Vt = s[active], Vt[active]
        self.c = U.T @ r
        self.f = float(np.linalg.norm(r))
        rperp = r - U @ self.c                      # part of r outside range(J), computed directly
        cperp = float(np.linalg.norm(rperp))
        self.cperp2 = cperp ** 2 if cperp > 1e-13 * self.f else 0.0
        self.nsolves = 0

    # coordinates of h(lam) in the right singular basis
    def _y(self, lam):
        self.nsolves += 1
        s, c = self.s, self.c
        if lam > 0:
            return -(s * c) / (s * s + lam)
        return -c / s

    def step(self, lam):
        return self.Vt.T @ self._y(lam)

    def lin_res(self, lam):
        """||r + J h(lam)||."""
        s, c = self.s, self.c
        if lam > 0:
            t = lam * c / (s * s + lam)
        else:
            t = np.zeros_like(c)
        return float(np.sqrt(t @ t + self.cperp2))

    def step_norm(self, lam):
        return float(np.linalg.norm(self._y(lam)))

    # ---- secular equation for the norm model -------------------------------------------
    def _omega(self, lam):
        d = self.s * self.s + lam
        w = float(np.sum(self.c ** 2 / d ** 2))
        dw = float(-2.0 * np.sum(self.c ** 2 / d ** 3))
        if self.cperp2 > 0:
            w += self.cperp2 / lam ** 2
            dw += -2.0 * self.cperp2 / lam ** 3
        return w, dw

    def norm_shift(self, beta, tol=1e-13, maxit=60):
        """Return lam* >= 0 with lam* = beta ||r + J h(lam*)|| (lam* = 0: undamped minimum-norm step)."""
        if self.f == 0.0:
            return 0.0, 0
        if self.cperp2 == 0.0:
            if beta * np.linalg.norm(self.c / self.s ** 2) <= 1:
                return 0.0, 0
            lam = 0.0
        else:
            lam = beta * np.sqrt(self.cperp2)
        it = 0
        for it in range(1, maxit + 1):          # Newton on theta(lam) = omega(lam)^{-1/2} = beta
            w, dw = self._omega(lam)
            theta = w ** -0.5
            dtheta = -0.5 * w ** -1.5 * dw
            new = lam + (beta - theta) / dtheta
            if abs(new - lam) <= tol * max(new, 1e-300):
                lam = new
                break
            lam = new
        return float(lam), it


def golub_kahan(matvec, rmatvec, r, k, reorth=True):
    """k steps of Golub-Kahan bidiagonalization started from r:  J V_k = U_{k+1} B_k.
    Returns (V_k, alphas, betas) with B_k lower bidiagonal: diag alphas[0:k], subdiag betas[1:k+1];
    betas[0] = ||r||.  Stops early at breakdown."""
    m = r.size
    beta1 = np.linalg.norm(r)
    if k < 0:
        raise ValueError("k must be nonnegative")
    if beta1 == 0 or k == 0:
        n = np.asarray(rmatvec(np.zeros_like(r))).size
        return np.zeros((n, 0)), np.empty(0), np.array([beta1])
    u = r / beta1
    v = rmatvec(u)
    alpha = np.linalg.norm(v)
    alphas, betas, V = [], [beta1], []
    if alpha == 0:
        return np.zeros((v.size, 0)), np.array(alphas), np.array(betas)
    v = v / alpha
    for j in range(k):
        V.append(v)
        alphas.append(alpha)
        jv = matvec(v)
        u = jv - alpha * u
        beta = np.linalg.norm(u)
        betas.append(beta)
        if j + 1 == k or beta <= 1e-14 * max(np.linalg.norm(jv), alpha):
            break
        u = u / beta
        jtu = rmatvec(u)
        w = jtu - beta * v
        if reorth:
            for q in V:
                w -= (q @ w) * q
        alpha = np.linalg.norm(w)
        if alpha <= 1e-14 * max(np.linalg.norm(jtu), beta):
            break
        v = w / alpha
    return np.array(V).T, np.array(alphas), np.array(betas)


class KrylovFactor(DenseFactor):
    """Projection of the subproblem on the Krylov space K_k(J^T J, J^T r); the small bidiagonal
    matrix B_k replaces J and beta_1 e_1 replaces r, so every shift and the secular equation are
    solved in the same space (shift invariance of Krylov spaces)."""

    def __init__(self, matvec, rmatvec, r, k):
        V, al, be = golub_kahan(matvec, rmatvec, r, k)
        kk = al.size
        B = np.zeros((kk + 1, kk))
        B[np.arange(kk), np.arange(kk)] = al
        B[np.arange(1, kk + 1), np.arange(kk)] = be[1:kk + 1]
        e1 = np.zeros(kk + 1)
        e1[0] = be[0]
        DenseFactor.__init__(self, B, e1)
        self.V, self.k = V, kk

    def step(self, lam):
        return self.V @ (self.Vt.T @ self._y(lam))
