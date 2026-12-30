"""Bures–Wasserstein geometry and Gaussian counterfactuals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

Array = NDArray[np.float64]


def _sym(X: Array) -> Array:
    return 0.5 * (X + X.T)


def spd_sqrt(S: ArrayLike) -> Array:
    """Symmetric square root of a symmetric positive definite matrix."""
    w, U = np.linalg.eigh(_sym(np.asarray(S, dtype=float)))
    if w[0] <= 0:
        raise ValueError(f"matrix is not positive definite (min eigenvalue {w[0]:.3g})")
    return (U * np.sqrt(w)) @ U.T


def brenier_matrix(S0: ArrayLike, S1: ArrayLike) -> Array:
    """Symmetric positive definite transport map B satisfying B S0 B = S1."""
    S0 = np.asarray(S0, dtype=float)
    S1 = np.asarray(S1, dtype=float)
    if S0.ndim != 2 or not len(S0) or S0.shape != S0.T.shape or S1.shape != S0.shape:
        raise ValueError("Covariances must be square matrices of the same dimension")
    if not (np.isfinite(S0).all() and np.isfinite(S1).all()):
        raise ValueError("Covariances must be finite")
    w, U = np.linalg.eigh(_sym(S0))
    if w[0] <= 0:
        raise ValueError(f"S0 is not positive definite (min eigenvalue {w[0]:.3g})")
    r = (U * np.sqrt(w)) @ U.T
    r_inv = (U / np.sqrt(w)) @ U.T
    return _sym(r_inv @ spd_sqrt(r @ S1 @ r) @ r_inv)


def log_map_gaussian(mean0, sigma0, mean1, sigma1):
    """Return (A, a) for the initial velocity a + A (x - mean0)."""
    B = brenier_matrix(sigma0, sigma1)
    a = np.asarray(mean1, dtype=float) - np.asarray(mean0, dtype=float)
    return B - np.eye(len(B)), a


def lyapunov_solve(Q: Array, C: Array) -> Array:
    """Solve X Q + Q X = C for symmetric positive definite Q."""
    lam, U = np.linalg.eigh(Q)
    K = (U.T @ C @ U) / (lam[:, None] + lam[None, :])
    return U @ K @ U.T


def tangent_derivative(A: Array, Q: Array, S: Array) -> Array:
    """Right-hand side of the transport ODE for both Euler and DOP853."""
    G = Q @ A @ S
    return lyapunov_solve(Q, G + G.T)


def parallel_transport(
    A0: ArrayLike,
    S0: ArrayLike,
    Bg: ArrayLike,
    *,
    t_eval: ArrayLike | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> Array:
    """Transport A0 from covariance S0 along the geodesic with map Bg.

    Return the endpoint matrix by default, or one matrix per time in t_eval.
    The translation component of a Gaussian tangent stays constant.
    """
    A0 = np.asarray(A0, dtype=float)
    S0 = np.asarray(S0, dtype=float)
    Bg = np.asarray(Bg, dtype=float)
    if (A0.ndim != 2 or not len(A0) or A0.shape != A0.T.shape
            or A0.shape != S0.shape or A0.shape != Bg.shape):
        raise ValueError("A0, S0 and Bg must be square matrices of the same dimension")
    if not all(np.isfinite(x).all() for x in (A0, S0, Bg)):
        raise ValueError("A0, S0 and Bg must be finite")
    A0 = _sym(A0)
    d = len(A0)
    S0_inv = np.linalg.inv(S0)

    # M_t and S_t are functions of Bg, so they share its eigenvectors.
    beta, V = np.linalg.eigh(_sym(Bg))
    if beta[0] <= 0:
        raise ValueError(f"Bg is not positive definite (min eigenvalue {beta[0]:.3g})")
    W = V.T @ S0_inv @ V  # S0^{-1} in the eigenbasis of Bg

    def rhs(t: float, y: Array) -> Array:
        A = y.reshape(d, d)
        m_inv = 1.0 / (1.0 + t * (beta - 1.0))
        Q = _sym((V * m_inv) @ W @ (V * m_inv).T)
        S = (V * ((1.0 - beta) * m_inv)) @ V.T
        return tangent_derivative(A, Q, S).ravel()

    t_span = (0.0, 1.0)
    if t_eval is not None:
        t_eval = np.asarray(t_eval, dtype=float)
        if (t_eval.ndim != 1 or not len(t_eval) or not np.isfinite(t_eval).all()
                or t_eval[0] < 0 or np.any(np.diff(t_eval) <= 0)):
            raise ValueError("t_eval must be a nonempty increasing sequence of nonnegative times")
        if 1 + t_eval[-1] * (beta[0] - 1) <= 0:
            raise ValueError("Geodesic becomes singular before the last requested time")
        t_span = (0.0, max(1.0, float(t_eval[-1])))
    sol = solve_ivp(rhs, t_span, A0.ravel(), method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"parallel transport ODE failed: {sol.message}")
    if t_eval is None:
        return _sym(sol.y[:, -1].reshape(d, d))
    path = sol.y.T.reshape(-1, d, d)
    return 0.5 * (path + path.transpose(0, 2, 1))


@dataclass(frozen=True)
class Counterfactual:
    """Transported tangent v1(x) = a + A (x - m2) at the treated measure
    N(m2, S2), and the counterfactual N(mean, cov) it generates."""

    a: Array  # translation part, m1 - m0
    A: Array  # transported linear part A_1
    m2: Array  # treated mean at time 0
    mean: Array  # counterfactual mean  m2 + a
    cov: Array  # counterfactual covariance (I + A) S2 (I + A)

    @property
    def T(self) -> Array:
        """Linear part I + A of the counterfactual map."""
        return np.eye(len(self.a)) + self.A

    @property
    def is_brenier(self) -> bool:
        return bool(np.linalg.eigvalsh(self.T)[0] >= 0)

    def map(self, x: ArrayLike) -> Array:
        """Push treated time-0 points (n x d) to their counterfactual at time 1."""
        x = np.asarray(x, dtype=float)
        return self.mean + (x - self.m2) @ self.T.T


def pt_counterfactual(
    m0: ArrayLike,
    S0: ArrayLike,
    m1: ArrayLike,
    S1: ArrayLike,
    m2: ArrayLike,
    S2: ArrayLike,
    **ode_kwargs,
) -> Counterfactual:
    """Counterfactual for the treated group."""
    m0, m1, m2 = (np.asarray(m, dtype=float) for m in (m0, m1, m2))
    S0, S1, S2 = (np.asarray(S, dtype=float) for S in (S0, S1, S2))
    if m0.ndim != 1 or m1.shape != m0.shape or m2.shape != m0.shape or S0.shape != (m0.size, m0.size):
        raise ValueError("Means must be vectors matching the covariance dimension")
    if not np.isfinite([m0, m1, m2]).all():
        raise ValueError("Means must be finite")
    if ode_kwargs.get("t_eval") is not None:
        raise ValueError("Use parallel_transport for a path, pt_counterfactual returns an endpoint")
    d = len(m0)
    A0, a = log_map_gaussian(m0, S0, m1, S1)
    Bg = brenier_matrix(S0, S2)
    A1 = parallel_transport(A0, S0, Bg, **ode_kwargs)
    T = np.eye(d) + A1
    return Counterfactual(a=a, A=A1, m2=m2, mean=m2 + a, cov=_sym(T @ S2 @ T))
