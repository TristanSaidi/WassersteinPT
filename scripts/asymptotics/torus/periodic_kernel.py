"""Periodic isotropic Sobolev H^5 gradient regression on the unit circle or 2-torus.

Potential Fourier weights are 1 at k=0 and (2*pi)^(-2)*|k|^(-10)
for k != 0. Mixed derivative coefficients are k k.T * |k|^(-10).
The unit-frequency gradient eigenvalues are therefore one on the uniform torus.
"""
from functools import lru_cache
from math import factorial

import numpy as np
from scipy.fft import irfft2
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import map_coordinates, spline_filter


_GRID = 512
_SPLINE_ORDER = 5


def _circle_kernel(delta):
    """The Fourier series sum_{k != 0} exp(2 pi i k delta)/k^8."""
    u = np.abs(delta - np.rint(delta))
    u2 = u * u
    b8 = (((u2 - 4*u + 14/3) * u2 - 7/3) * u2 + 2/3) * u2 - 1/30
    return -(2 * np.pi)**8 / factorial(8) * b8


@lru_cache(maxsize=1)
def _torus_kernel_grids():
    # The omitted absolute tail in each entry is at most (8/6)*(G/2-1)^(-6):
    # the shell max_i |k_i|=q contains 8q frequencies of magnitude >=q.
    k = np.fft.fftfreq(_GRID, d=1/_GRID)
    ell = np.fft.rfftfreq(_GRID, d=1/_GRID)
    ku, kv = np.broadcast_arrays(k[:, None], ell[None, :])
    sq = ku*ku + kv*kv
    sq[0, 0] = 1
    weights = sq**-5
    weights[0, 0] = 0
    # Omit both Nyquist lines so every retained mode has its exact negative.
    weights[_GRID//2, :] = 0
    weights[:, _GRID//2] = 0
    grids = []
    for first, second in ((ku, ku), (ku, kv), (kv, kv)):
        values = irfft2(first * second * weights, s=(_GRID, _GRID)) * _GRID**2
        coeffs = spline_filter(values, order=_SPLINE_ORDER, mode="grid-wrap")
        grids.append(coeffs)
    return grids


def _gradient_matrix(x, y):
    """Assemble mixed kernel derivatives, indexed point first, coordinate second."""
    dim = x.shape[1]
    if dim == 1:
        return _circle_kernel(x[:, 0, None] - y[None, :, 0])
    gram = np.empty((len(x) * dim, len(y) * dim), order="F")
    for start in range(0, len(x), 128):
        stop = min(start + 128, len(x))
        delta = x[start:stop, None, :] - y[None, :, :]
        coordinates = np.moveaxis(delta, -1, 0) * _GRID
        block = gram[dim*start:dim*stop]
        for (i, j), grid in zip(((0, 0), (0, 1), (1, 1)), _torus_kernel_grids()):
            entries = map_coordinates(grid, coordinates, order=_SPLINE_ORDER,
                                      mode="grid-wrap", prefilter=False)
            block[i::dim, j::dim] = entries
            if i != j:
                block[j::dim, i::dim] = entries
    return gram


class _GradientField:
    def __init__(self, centers, coefficients):
        self.centers = centers
        self.coefficients = coefficients

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        shape = x.shape
        d = self.centers.shape[1]
        if d == 2 and (x.ndim < 1 or shape[-1] != 2):
            raise ValueError("2-torus queries must have final dimension 2")
        points = x.reshape(-1, d)
        result = np.empty_like(points)
        for start in range(0, len(points), 256):
            stop = min(start + 256, len(points))
            matrix = _gradient_matrix(points[start:stop], self.centers)
            result[start:stop] = (matrix @ self.coefficients).reshape(-1, d)
        return result.reshape(shape)


def fit_gradient(x, y, ridge):
    """Return the fitted gradient for mean squared vector loss + ridge * ||f||^2."""
    centers = np.array(x, dtype=float, copy=True)
    values = np.asarray(y, dtype=float)
    if centers.ndim == 1:
        centers = centers[:, None]
    if values.ndim == 1:
        values = values[:, None]
    if (centers.ndim != 2 or centers.shape != values.shape or not len(centers)
            or centers.shape[1] not in (1, 2)):
        raise ValueError("x and y must contain paired scalar or two-dimensional observations")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive and finite")
    centers %= 1
    gram = _gradient_matrix(centers, centers)
    gram.flat[::len(gram) + 1] += len(centers) * ridge
    factor = cho_factor(gram, lower=True, check_finite=False, overwrite_a=True)
    coefficients = cho_solve(factor, values.ravel(), check_finite=False)
    return _GradientField(centers, coefficients)
