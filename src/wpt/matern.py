"""Weighted Euclidean Matérn RKHS tangent projection on a single empirical cloud.

Inputs and outputs use the caller's coordinate system. One scalar RMS radius sets
the length unit, so the projection preserves the Euclidean metric up to scale.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from tempfile import TemporaryDirectory
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial.distance import cdist
from scipy.special import k0, k1


@dataclass
class ProjectionInfo:
    n: int
    dimension: int
    n_eff: float
    tau: float
    matern_order: float
    spatial_scale: float
    length_in_pc_units: float
    ridge: float
    iterations: int
    relative_residual: float
    radial_storage: str
    exact_kernel: bool
    converged: bool
    runtime_seconds: float


def radial_terms(left, right, p, length):
    """Mixed derivative coefficients A, B for K_xy = A I - B (x-y)(x-y)^T."""
    scale2 = 2 * p / length**2
    squared = scale2 * cdist(left, right, "sqeuclidean")
    z = np.sqrt(squared)
    if p == int(p):
        positive = np.where(z == 0, 1.0, z)
        previous = positive * k1(positive)
        previous[z == 0] = 1.0
        current = previous + 0.5 * squared * k0(positive)
        order = 2.0
    else:
        # Normalized Matérn profiles at orders 1/2 and 3/2.
        previous = np.exp(-z)
        current = (1 + z) * previous
        order = 1.5
    while order < p - 1:
        previous, current = current, current + squared * previous / (4 * order * (order - 1))
        order += 1
    return (current * (scale2 / (2 * (p-1))),
            previous * (scale2**2 / (4 * (p-1) * (p-2))))


def _dense_cross(left, right, p, length):
    n, d = left.shape
    matrix = np.empty((n*d, len(right)*d), order="F")
    chunk = max(1, min(128, 2**20 // (len(right)*d**2)))
    for start in range(0, n, chunk):
        stop = min(start+chunk, n)
        delta = left[start:stop, None, :] - right[None, :, :]
        a, b = radial_terms(left[start:stop], right, p, length)
        blocks = -np.einsum("ij,ija,ijb->iajb", b, delta, delta)
        for axis in range(d):
            blocks[:, axis, :, axis] += a
        matrix[start*d:stop*d] = blocks.reshape((stop-start)*d, -1)
    return matrix


def _apply_chunk(left, right, a, b, velocity, right_dot):
    # Contract the two factors of x-y without storing n x m x d arrays.
    inner = left @ velocity.T
    inner -= right_dot
    inner *= b
    return a @ velocity + inner @ right - left * inner.sum(axis=1)[:, None]


@contextmanager
def _radial_operator(points, p, length, cache_mb):
    n, d = points.shape
    radial_bytes = 16 * n*n
    chunk = min(n, max(1, (32 * 2**20) // (8*n)))
    with TemporaryDirectory(prefix="wpt-matern-") as folder:
        if radial_bytes <= cache_mb * 2**20:
            a, b = (np.empty((n, n)) for _ in range(2))
            mode = "memory"
        elif radial_bytes <= 0.45 * disk_usage(folder).free:
            a, b = (np.memmap(Path(folder) / key, dtype=float, mode="w+", shape=(n, n))
                    for key in ("isotropic", "outer"))
            mode = "disk"
        else:
            # Capacity fallback for large clouds computes the same derivatives on demand.
            a = b = None
            mode = "on-demand"
        if a is not None:
            for start in range(0, n, chunk):
                stop = min(start+chunk, n)
                a[start:stop], b[start:stop] = radial_terms(points[start:stop], points, p, length)

        def multiply(velocity):
            right_dot = np.sum(points * velocity, axis=1)
            result = np.empty((n, d))
            for start in range(0, n, chunk):
                stop = min(start+chunk, n)
                left = points[start:stop]
                terms = radial_terms(left, points, p, length) if a is None else (a[start:stop], b[start:stop])
                result[start:stop] = _apply_chunk(left, points, *terms, velocity, right_dot)
            return result

        yield multiply, mode


def _preconditioner(points, roots, p, length, shift):
    # Nyström is used exclusively to accelerate CG. The residual uses the full kernel.
    n, d = points.shape
    count = min(n, max(4, min(192 // d, (96 * 2**20) // (8*n*d*d))))
    centers = points[np.linspace(0, n-1, count, dtype=int)]
    cross = _dense_cross(points, centers, p, length)
    cross *= np.repeat(roots, d)[:, None]
    core = shift * _dense_cross(centers, centers, p, length) + cross.T @ cross
    core.flat[::len(core)+1] += 1e-9 * np.max(np.diag(core))
    factor = cho_factor(core, lower=True, check_finite=False, overwrite_a=True)

    def precondition(v):
        return (v - cross @ cho_solve(factor, cross.T @ v, check_finite=False)) / shift

    return LinearOperator((n*d, n*d), matvec=precondition, dtype=float)


def project(points, velocities, weights=None, *, tau=19, length=0.5, ridge_constant=0.1,
            rtol=1e-8, cache_mb=512, return_info=False):
    """Project velocities at the support of a positive-weight empirical measure.

    The weighted ridge objective is sum_i w_i |grad f(u_i)-v_i/R|² + lambda ||f||².
    Here u_i=(x_i-mean)/R, R is the weighted RMS radius, and tau is the Sobolev
    order. The returned velocities are R grad f(u_i). Supply the support after
    aggregation, since the ridge schedule uses its effective sample size.
    """
    started = perf_counter()
    x = np.asarray(points, dtype=float)
    v = np.asarray(velocities, dtype=float)
    if x.ndim != 2 or v.shape != x.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(v).all():
        raise ValueError("Expected finite, matching (n,d) locations and velocities")
    n, d = x.shape
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (n,) or np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("The support must contain exactly its positive-mass atoms")
    if length <= 0 or ridge_constant <= 0 or not 0 < rtol < 1 or cache_mb < 0:
        raise ValueError("Invalid kernel scale, ridge multiplier, cache size, or tolerance")
    weights = weights / weights.sum()
    p = tau - d/2
    if p < 3 or 2*p != int(2*p):
        raise ValueError("This implementation requires integer or half-integer Matérn order p >= 3")
    n_eff = 1 / np.dot(weights, weights)
    ridge = ridge_constant * n_eff**(-2*(tau-1)/(2*(tau-1)+d))
    shift = n * ridge
    centered = x - weights @ x
    radius = float(np.sqrt(weights @ np.sum(centered**2, axis=1)))
    if radius == 0:
        # A unit length simply fixes the definition of a kernel on a singleton.
        radius = 1.0
    centers = np.ascontiguousarray(centered / radius)
    target = np.ascontiguousarray(v / radius)
    roots = np.sqrt(n * weights)
    rhs = (target * roots[:, None]).ravel()
    iterations = 0
    if n*d <= 1600:
        weighted = _dense_cross(centers, centers, p, length)
        flat_roots = np.repeat(roots, d)
        weighted *= flat_roots[:, None]
        weighted *= flat_roots[None, :]
        weighted.flat[::n*d+1] += shift
        factor = cho_factor(weighted, lower=True, check_finite=False)
        coeff = cho_solve(factor, rhs, check_finite=False)
        residual = weighted @ coeff - rhs
        mode = "dense"
    else:
        with _radial_operator(centers, p, length, cache_mb) as (multiply, mode):
            def apply(h):
                k_h = multiply(roots[:, None] * h.reshape(n, d))
                return (roots[:, None] * k_h).ravel() + shift*h

            def count_iteration(_):
                nonlocal iterations
                iterations += 1

            operator = LinearOperator((n*d, n*d), matvec=apply, dtype=float)
            preconditioner = _preconditioner(centers, roots, p, length, shift)
            coeff, status = cg(operator, rhs, M=preconditioner, rtol=rtol, atol=0,
                               callback=count_iteration, maxiter=2500)
            if status:
                raise ArithmeticError(f"Gradient projection CG returned status {status}")
            residual = apply(coeff) - rhs
    relative = np.linalg.norm(residual) / max(np.linalg.norm(rhs), np.finfo(float).tiny)
    if not np.isfinite(relative) or relative > max(2*rtol, 1e-12):
        raise ArithmeticError(f"Gradient projection residual {relative:g} exceeds tolerance")
    # K D c recovered from its already-computed exact full-operator product.
    fitted = radius * ((rhs + residual - shift*coeff).reshape(n, d) / roots[:, None])
    if return_info:
        info = ProjectionInfo(n, d, float(n_eff), tau, p, radius, length*radius,
                              float(ridge), iterations, float(relative), mode,
                              True, True, perf_counter() - started)
        return fitted, asdict(info)
    return fitted
