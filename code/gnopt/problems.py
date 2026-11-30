"""Test problems: Nesterov's oscillator systems and a small multilayer-perceptron least-squares problem."""
import numpy as np


class Oscillator:
    """F_1 = x_1 - 1, F_i = x_i - phi(x_{i-1}) (Nesterov's test systems); x* = (1, ..., 1),
    x0 = (-1, 1, ..., 1).  kind = 'chebyshev': phi(t) = 2 t^2 - 1;  kind = 'trig': phi(t) = -cos(pi t)."""

    def __init__(self, n, kind="chebyshev"):
        self.n = self.m = n
        self.kind = kind
        self.x0 = np.ones(n); self.x0[0] = -1.0
        if kind == "chebyshev":
            self.phi = lambda t: 2 * t * t - 1
            self.dphi = lambda t: 4 * t
        else:
            self.phi = lambda t: -np.cos(np.pi * t)
            self.dphi = lambda t: np.pi * np.sin(np.pi * t)

    def F(self, x):
        r = x.copy()
        r[0] -= 1.0
        r[1:] -= self.phi(x[:-1])
        return r

    def J(self, x):
        n = self.n
        Jm = np.eye(n)
        Jm[np.arange(1, n), np.arange(n - 1)] = -self.dphi(x[:-1])
        return Jm


class MLPLeastSquares:
    """Residuals r_j(w) = net(a_j; w) - b_j for a one-hidden-layer tanh network with scalar output."""

    def __init__(self, A, b, hidden, seed=0, scale=0.5):
        self.A, self.b = A, b
        self.N, self.d = A.shape
        self.hd = hidden
        self.m = self.N
        self.n = hidden * (self.d + 1) + hidden + 1
        rng = np.random.default_rng(seed)
        self.x0 = scale * rng.normal(size=self.n) / np.sqrt(self.d)

    def unpack(self, w):
        hd, d = self.hd, self.d
        W1 = w[:hd * d].reshape(hd, d)
        b1 = w[hd * d:hd * d + hd]
        w2 = w[hd * d + hd:hd * d + 2 * hd]
        b2 = w[-1]
        return W1, b1, w2, b2

    def F(self, w):
        W1, b1, w2, b2 = self.unpack(w)
        Z = np.tanh(self.A @ W1.T + b1)
        return Z @ w2 + b2 - self.b

    def J(self, w):
        W1, b1, w2, b2 = self.unpack(w)
        Z = np.tanh(self.A @ W1.T + b1)              # N x hd
        D = (1 - Z * Z) * w2                         # N x hd
        JW1 = (D[:, :, None] * self.A[:, None, :]).reshape(self.N, -1)
        return np.hstack([JW1, D, Z, np.ones((self.N, 1))])
