"""Exact mixed-derivative Matérn kernel ridge regression with bounded working memory."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg

# Allow direct script invocation from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.wpt.sweep_kernel import gradient_matrix, radial_terms


@dataclass
class Model:
    centers: np.ndarray
    coefficients: np.ndarray
    p: int
    length: float
    relative_residual: float


def apply_gradient(left, right, a, b, vectors):
    # Contract the two displacement factors separately to avoid an n x m x d x d array.
    contraction = left @ vectors.T
    contraction -= np.sum(right * vectors, axis=1)
    contraction *= b
    result = a @ vectors
    result += contraction @ right
    result -= left * contraction.sum(axis=1)[:, None]
    return result


def _preconditioner(points, p, length, shift):
    # A small Nyström approximation is used only in the preconditioner. The
    # Krylov operator and stopping residual use all centers and the exact kernel.
    d = points.shape[1]
    count = min(len(points), max(8, 192 // d))
    centers = points[np.linspace(0, len(points) - 1, count, dtype=int)]
    cross = gradient_matrix(points, centers, p, length)
    core = gradient_matrix(centers, centers, p, length)
    core *= shift
    core += cross.T @ cross
    # Near-coincident centers can make the preconditioner numerically singular.
    # A small diagonal term affects the preconditioner alone.
    core.flat[::len(core) + 1] += 1e-9 * np.max(np.diag(core))
    factor = cho_factor(core, lower=True, check_finite=False, overwrite_a=True)

    def apply(values):
        correction = cho_solve(factor, cross.T @ values, check_finite=False)
        return (values - cross @ correction) / shift

    return LinearOperator((len(points) * d,) * 2, matvec=apply, dtype=float)


def fit(points, values, ridge, p, length=0.5):
    """Fit the exact empirical gradient objective with equal observation weights."""
    points = np.ascontiguousarray(points, dtype=float)
    values = np.ascontiguousarray(values, dtype=float)
    if points.ndim != 2 or values.shape != points.shape or not len(points):
        raise ValueError("points and responses must have matching nonempty 2D shapes")
    if int(p) != p or p < 3 or length <= 0 or ridge <= 0:
        raise ValueError("require integer Matérn p >= 3 and positive length and ridge")
    p = int(p)
    n, d = points.shape
    size = n * d
    rhs = values.ravel()
    shift = n * ridge
    if size <= 1550:
        gram = gradient_matrix(points, points, p, length)
        gram.flat[::size + 1] += shift
        factor = cho_factor(gram, lower=True, overwrite_a=False, check_finite=False)
        coefficients = cho_solve(factor, rhs, check_finite=False)
        residual = gram @ coefficients - rhs
    else:
        a, b = radial_terms(points, points, p, length)

        def apply(coefficients):
            v = coefficients.reshape(n, d)
            return apply_gradient(points, points, a, b, v).ravel() + shift * coefficients

        operator = LinearOperator((size, size), matvec=apply, dtype=float)
        preconditioner = _preconditioner(points, p, length, shift)
        coefficients, info = cg(operator, rhs, M=preconditioner, rtol=1e-8, atol=0.0, maxiter=1500)
        if info:
            raise ArithmeticError(f"Matérn conjugate gradient solver returned status {info}")
        residual = apply(coefficients) - rhs
    residual_norm = np.linalg.norm(residual) / max(np.linalg.norm(rhs), np.finfo(float).tiny)
    if residual_norm > 2e-8:
        raise ArithmeticError(f"Matérn linear system has relative residual {residual_norm:g}")
    return Model(points, coefficients.reshape(n, d), p, length, residual_norm)


def predict(model, points):
    points = np.ascontiguousarray(points, dtype=float)
    predictions = np.empty_like(points)
    for start in range(0, len(points), 256):
        stop = min(start + 256, len(points))
        part = points[start:stop]
        a, b = radial_terms(part, model.centers, model.p, model.length)
        predictions[start:stop] = apply_gradient(part, model.centers, a, b, model.coefficients)
    return predictions
