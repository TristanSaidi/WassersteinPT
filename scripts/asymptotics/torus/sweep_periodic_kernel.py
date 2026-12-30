"""Gradient ridge regression in a periodic Sobolev H^19-equivalent RKHS.

K(x,y) is the unit-variance Matérn kernel of length 0.5 and smoothness
p=19-d/2 on the product of radius-1/(2*pi) circles in R^(2d). Restriction
of H^(p+d)(R^(2d)) to this smooth compact manifold gives H^(p+d/2)(T^d)
by the Sobolev trace and extension theorems. The embedding is isometric in
the standard unit-period flat torus coordinates.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg

# The study archive can place the Euclidean kernel alongside this module.
# In the full study tree it lives immediately above the torus experiments.
_kernel_dir = Path(__file__).resolve().parent
if not (_kernel_dir / "sweep_kernel.py").is_file():
    _kernel_dir = _kernel_dir.parent
if str(_kernel_dir) not in sys.path:
    sys.path.append(str(_kernel_dir))
from sweep_kernel import apply_gradient, radial_terms


_LENGTH = 0.5
_TAU = 19
_TWO_PI = 2 * np.pi
_DIMENSIONS = (2, 4, 8, 12, 16)


@dataclass
class _Points:
    angles: np.ndarray
    embedded: np.ndarray
    frame: np.ndarray

    def __getitem__(self, index):
        return _Points(self.angles[index], self.embedded[index], self.frame[index])


def _embed(x):
    angles = _TWO_PI * (np.asarray(x, dtype=float) % 1.0)
    cosines, sines = np.cos(angles), np.sin(angles)
    embedded = np.hstack((cosines, sines)) / _TWO_PI
    frame = np.hstack((-sines, cosines))
    return _Points(angles, embedded, frame)


def _apply(left, right, a, b, vectors):
    """Lift tangent coefficients, apply ambient Matérn derivatives, pull back."""
    d = vectors.shape[1]
    lifted = np.hstack((vectors * right.frame[:, :d], vectors * right.frame[:, d:]))
    ambient = apply_gradient(left.embedded, right.embedded, a, b, lifted)
    return ambient[:, :d] * left.frame[:, :d] + ambient[:, d:] * left.frame[:, d:]


def _matrix(left, right, p):
    """Mixed derivatives as a dense matrix, indexed point first."""
    n, d = left.angles.shape
    m = len(right.angles)
    matrix = np.empty((n*d, m*d), order="F")
    chunk = max(1, min(128, 2_000_000 // (m*d*d)))
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        angle = left.angles[start:stop, None, :] - right.angles[None, :, :]
        a, b = radial_terms(left.embedded[start:stop], right.embedded, p, _LENGTH)
        sine = np.sin(angle) / _TWO_PI
        blocks = -np.einsum("ij,ija,ijb->iajb", b, sine, sine)
        diagonal = a[:, :, None] * np.cos(angle)
        for j in range(d):
            blocks[:, j, :, j] += diagonal[:, :, j]
        matrix[d*start:d*stop] = blocks.reshape((stop-start)*d, m*d)
    return matrix


def _preconditioner(points, p, shift):
    n, d = points.angles.shape
    count = min(n, max(8, 192 // d))
    landmarks = points[np.linspace(0, n-1, count, dtype=int)]
    cross = _matrix(points, landmarks, p)
    core = shift * _matrix(landmarks, landmarks, p) + cross.T @ cross
    # This stabilizes only the low-rank preconditioner.
    core.flat[::len(core)+1] += 1e-9 * np.max(np.diag(core))
    factor = cho_factor(core, lower=True, check_finite=False, overwrite_a=True)

    def apply(v):
        correction = cho_solve(factor, cross.T @ v, check_finite=False)
        return (v - cross @ correction) / shift

    return LinearOperator((n*d, n*d), matvec=apply, dtype=float)


@dataclass
class _GradientField:
    points: _Points
    coefficients: np.ndarray
    p: int
    relative_residual: float

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        d = self.coefficients.shape[1]
        if x.ndim < 1 or x.shape[-1] != d:
            raise ValueError(f"queries must have final dimension {d}")
        queries = x.reshape(-1, d)
        result = np.empty_like(queries)
        for start in range(0, len(queries), 256):
            stop = min(start + 256, len(queries))
            part = _embed(queries[start:stop])
            a, b = radial_terms(part.embedded, self.points.embedded, self.p, _LENGTH)
            result[start:stop] = _apply(part, self.points, a, b, self.coefficients)
        return result.reshape(x.shape)


def fit_gradient(x, y, ridge):
    """Fit mean squared vector loss plus ridge times squared potential RKHS norm."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (x.ndim != 2 or x.shape != y.shape or not len(x)
            or x.shape[1] not in _DIMENSIONS):
        raise ValueError("x and y must have equal shape (n,d) in a study dimension")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive and finite")
    n, d = x.shape
    points = _embed(x)
    p = _TAU - d // 2
    size = n*d
    shift = n * ridge
    rhs = y.ravel()
    if size <= 1550:
        matrix = _matrix(points, points, p)
        matrix.flat[::size+1] += shift
        factor = cho_factor(matrix, lower=True, check_finite=False)
        coef = cho_solve(factor, rhs, check_finite=False)
        residual = matrix @ coef - rhs
    else:
        a, b = radial_terms(points.embedded, points.embedded, p, _LENGTH)

        def product(v):
            kernel_part = _apply(points, points, a, b, v.reshape(n,d))
            return kernel_part.ravel() + shift * v

        op = LinearOperator((size, size), matvec=product, dtype=float)
        coef, status = cg(op, rhs, M=_preconditioner(points, p, shift),
                          rtol=1e-8, atol=0.0, maxiter=1500)
        if status:
            raise ArithmeticError(f"periodic Matérn CG returned status {status}")
        residual = product(coef) - rhs
    relative = np.linalg.norm(residual) / max(np.linalg.norm(rhs), np.finfo(float).tiny)
    if not np.isfinite(relative) or relative > 2e-8:
        raise ArithmeticError(f"periodic Matérn relative residual {relative:g}")
    return _GradientField(points, coef.reshape(n,d), p, relative)
