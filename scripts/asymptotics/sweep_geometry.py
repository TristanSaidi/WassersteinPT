"""Closed-form projection and parallel transport on even-dimensional ellipsoids."""

import numpy as np
from scipy.stats import qmc


def _pair_count(d):
    if d < 2 or d % 2:
        raise ValueError("The paired-axis benchmark requires a positive even dimension.")
    return d // 2


def axes(d):
    """Diagonal entries of the source and target semiaxis matrices."""
    pairs = _pair_count(d)
    return np.tile([1.0, 0.6], pairs), np.tile([0.5, 1.0], pairs)


def _ball_from_uniform(uniform):
    # Paired squared radii plus unused radius have the Dirichlet(1,...,1)
    # law. Uniform order-statistic spacings sample this simplex exactly.
    pairs = _pair_count(uniform.shape[1])
    knots = np.sort(uniform[:, :pairs], axis=1)
    radii = np.sqrt(np.diff(knots, axis=1, prepend=0.0))
    angles = 2 * np.pi * uniform[:, pairs:]
    points = np.empty_like(uniform)
    points[:, ::2] = radii * np.cos(angles)
    points[:, 1::2] = radii * np.sin(angles)
    return points


def unit_ball_samples(rng, n, d):
    """Draw n independent, volume-uniform points in the full d-ball."""
    return _ball_from_uniform(rng.random((n, d)))


def evaluation_ball(n_power, d):
    """Volume-uniform integration rule independent of the training sample."""
    sobol = qmc.Sobol(d, scramble=True, seed=918)
    return _ball_from_uniform(sobol.random_base2(n_power))


def projection_truth(x):
    """Gradient of the sum of the two-dimensional benchmark potentials."""
    first, second = x[:, ::2], x[:, 1::2]
    field = np.empty_like(x)
    field[:, ::2] = 0.6 * np.cos(3 * first) * np.cos(4 * second) + 0.35 * second
    field[:, 1::2] = -0.8 * np.sin(3 * first) * np.sin(4 * second) + 0.35 * first
    return field


def projection_input(x):
    """Add a divergence-free rotation tangent to the source ellipsoid."""
    start, _ = axes(x.shape[1])
    standardized = x / start
    rotation = np.empty_like(x)
    rotation[:, ::2] = -standardized[:, 1::2]
    rotation[:, 1::2] = standardized[:, ::2]
    return projection_truth(x) + 0.8 * start * rotation


def wpt_initial(x):
    """Gradient of the sum of cross-products of paired coordinates."""
    return x.reshape(len(x), -1, 2)[:, :, ::-1].reshape(x.shape)


def wpt_truth(x, time=1.0):
    """Exact parallel field along the ellipsoidal displacement interpolant."""
    start, end = axes(x.shape[1])
    current = (1 - time) * start + time * end
    return (np.linalg.norm(start) / np.linalg.norm(current)) * wpt_initial(x)


def population_error(d, N):
    """Target L2 error of N exact advect-and-project steps."""
    if N < 1:
        raise ValueError("The number of time steps must be positive.")
    start, end = axes(d)
    path = np.linspace(start, end, N + 1)
    coefficients = np.sum(path[:-1] * path[1:], axis=1) / np.sum(path[1:]**2, axis=1)
    exact = np.linalg.norm(start) / np.linalg.norm(end)
    # For a uniform unit d-ball, E[U U^T] = I/(d+2).
    return abs(np.prod(coefficients) - exact) * np.linalg.norm(end) / np.sqrt(d + 2)
