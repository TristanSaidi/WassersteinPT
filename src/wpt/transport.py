"""Empirical Wasserstein parallel transport with RKHS tangent projection.

Build with make -C src/wpt (C++17, optional OpenMP and AVX-512).
Requires Python 3, NumPy and SciPy with cg(rtol=...).
Use from the repository root via "from src.wpt import empirical_wpt".

    field = empirical_wpt(source, target, initial_velocity, rng=42)
    transported_velocity = field(query_points)

The study uses equal atom weights, one source observation per target,
and a length-0.5 Matérn potential of Sobolev order 19.
"""

import ctypes as ct
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

from . import solve

HERE = Path(__file__).resolve().parent
DIMS = (2, 4, 8, 12, 16)
F64 = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
I32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


def _points(values, periodic):
    points = np.ascontiguousarray(values, dtype=np.float64)
    if points.ndim != 2 or not len(points) or points.shape[1] not in DIMS:
        raise ValueError(f"Expected a nonempty (n, d) array with d in {DIMS}")
    if not np.all(np.isfinite(points)):
        raise ValueError("Coordinates must be finite")
    if periodic:
        return points % 1.0
    # The Euclidean interpolation table covers squared distances up to four.
    if np.any(np.sum(points**2, axis=1) > 1 + 1e-12):
        raise ValueError("This Euclidean kernel is tabulated for the unit ball")
    return points


def _threads(threads):
    if not isinstance(threads, (int, np.integer)) or threads < 1:
        raise ValueError("threads must be a positive integer")
    return int(threads)


def target_potential(x,y,torus):
    if not torus:
        return np.zeros(len(y))
    potential = np.zeros(len(y))
    for j in range(x.shape[1]):
        order = np.argsort(y[:, j])
        knots = y[order, j]
        matched = np.sort(x[:, j])
        gradient = 2 * (knots - matched)
        spacing = np.diff(knots, append=knots[0] + 1)
        average = (gradient + np.roll(gradient, -1)) / 2
        increments = spacing * (average - spacing @ average)
        potential[order] += np.r_[0.0, np.cumsum(increments)[:-1]]
    return potential


def _coupling(x, y, torus, backend, threads=4):
    """Return the source index for each target and the mean duality gap."""
    if x.shape != y.shape or len(x) < 2:
        raise ValueError("Expected equal sample sizes of at least two in a common dimension")
    lib = ct.CDLL(str(backend))
    lib.assign_equal.restype = ct.c_double
    lib.assign_equal.argtypes = [ct.c_int]*3 + [F64]*3 + [I32,ct.c_int,ct.c_int]
    n, d = x.shape
    if not torus:
        # Scaling adds only row and column potentials to squared costs.
        sx, sy = x.std(axis=0), y.std(axis=0)
        scale = np.sqrt(np.divide(sx, sy, out=np.ones_like(sx), where=(sx > 0) & (sy > 0)))
        x, y = x/scale, y*scale
    potential = target_potential(x, y, torus)
    permutation = np.empty(n, dtype=np.int32)
    target_columns = np.ascontiguousarray(y.T)
    for count in (48 if d<=4 else 32, 96, 192, 384):
        gap = lib.assign_equal(n, d, int(torus), x, target_columns, potential,
                               permutation, count, threads)
        if 0 <= gap < 3e-12:
            np.testing.assert_array_equal(np.sort(permutation), np.arange(n))
            return permutation, gap
    raise ArithmeticError(f'no full assignment certificate at n={n}, d={d}, gap={gap}')


def _ridge(n, d):
    return 0.1 * n ** (-36 / (36 + d))


def _steps(n, d):
    return max(2, round(1.5 * n ** (18 / (90 + 2*d))))


def _project(x, velocities, ridge, periodic, lib, threads, tol, verbose=False):
    n, d = x.shape
    values = np.ascontiguousarray(velocities, dtype=np.float64)
    if values.shape != x.shape or not np.isfinite(values).all():
        raise ValueError("Expected one finite velocity vector per point")
    if not np.any(values):
        return solve.Field(x, values, periodic, lib, threads), 0.0, 0
    if d == 2:
        rank = 128 if n < 2048 else 256
    else:
        degree = {4: 6, 8: 3, 12: 2, 16: 2} if n < 1800 else {4: 9, 8: 5, 12: 4, 16: 3}
        rank = -degree[d]
    return solve.solve(x, values, ridge, periodic, lib, threads, verbose, rank=rank, tol=tol)


def project(points, velocities, *, periodic=False, ridge=None, threads=4):
    """Fit the standalone RKHS gradient and return a callable field."""
    x = _points(points, periodic)
    threads = _threads(threads)
    if ridge is None:
        ridge = _ridge(*x.shape)
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    lib = solve.backend(HERE / "kernel.so")
    field, _, _ = _project(x, velocities, ridge, periodic, lib, threads, 5e-6)
    return field


def empirical_wpt(source, target, initial_velocity, *, periodic=False, steps=None,
                  rng=None, threads=4):
    """Return a callable endpoint field from the empirical transport plan.

    Both samples are (n, d) arrays for d in {2, 4, 8, 12, 16}.
    Use the Euclidean unit ball or set periodic=True for the unit flat torus.
    initial_velocity accepts a batch of points and returns a vector per row.
    It may also be an array of velocities aligned with the source rows.
    rng accepts a NumPy Generator or seed for the disjoint target blocks.
    """
    x = _points(source, periodic)
    y = _points(target, periodic)
    n, d = x.shape
    if x.shape != y.shape or n < 2:
        raise ValueError("Expected equal sample sizes of at least two in a common dimension")
    threads = _threads(threads)
    if steps is None:
        steps = _steps(n, d)
    if not isinstance(steps, (int, np.integer)) or not 1 <= steps <= len(y):
        raise ValueError("steps must be an integer from 1 to the target count")
    if not callable(initial_velocity):
        initial_velocity = np.asarray(initial_velocity, dtype=float)
        if initial_velocity.shape != x.shape or not np.isfinite(initial_velocity).all():
            raise ValueError("Expected one finite initial velocity per source")

    lib = solve.backend(HERE / "kernel.so")
    permutation, _ = _coupling(x, y, periodic, HERE / "assignment.so", threads)
    field, _, _ = _transport(x, y, initial_velocity, periodic, steps, rng, permutation, lib, threads)
    return field


def _transport(x, y, initial_velocity, periodic, steps, rng, permutation, lib, threads, verbose=False):
    """Advance a supplied plan and retain solver diagnostics for the sweeps."""
    d = x.shape[1]
    rng = np.random.default_rng(rng)
    paths = len(y) // steps
    ridge = _ridge(paths, d)
    max_residual = iterations = 0
    blocks = rng.permutation(len(y))[:steps*paths].reshape(steps, paths)
    field = None
    for j, block in enumerate(blocks):
        indices = permutation[block]
        starts = x[indices]
        delta = y[block] - starts
        if periodic:
            delta -= np.floor(delta + 0.5)
        previous = starts + (j / steps) * delta
        if periodic:
            previous %= 1
        if j:
            values = field(previous)
        elif callable(initial_velocity):
            values = np.asarray(initial_velocity(previous), dtype=float)
        else:
            values = initial_velocity[indices]
        if values.shape != starts.shape:
            raise ValueError("The velocity field must return one vector per input point")

        if j + 1 == steps:
            # Each target receives exactly one velocity under the permutation.
            centers = y[block]
        else:
            centers = starts + ((j + 1) / steps) * delta
            if periodic:
                centers %= 1
        field, residual, count = _project(centers, values, ridge, periodic, lib, threads, 1e-5, verbose)
        max_residual = max(max_residual, residual)
        iterations += count
    return field, max_residual, iterations
