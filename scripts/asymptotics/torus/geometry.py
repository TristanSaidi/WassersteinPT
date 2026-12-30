"""Exact Wasserstein geodesic and parallel field on the unit flat torus.

Both probabilities and integrals use normalized Haar measure on [0,1)^d.
Vectors are in the canonical flat tangent frame, with the usual Euclidean norm.
"""

import numpy as np
from scipy.stats import qmc


AMPLITUDE = 0.55
K = AMPLITUDE / np.sqrt(2)
PERIOD = 2 * np.pi


def unit_samples(rng, n, d):
    """IID samples from the uniform source law."""
    return rng.random((n, d))


def evaluation_points(power, d, seed=918):
    """Independent scrambled Sobol integration points for the source law."""
    return qmc.Sobol(d, scramble=True, seed=seed).random_base2(power)


def map_points(x, t=1.0):
    """F_t from the uniform source to the product law along the geodesic."""
    x = np.asarray(x, dtype=float)
    return np.mod(x + t * AMPLITUDE / PERIOD * np.sin(PERIOD * x), 1)


def inverse_map(y, t=1.0):
    """Invert F_t by Newton iterations on its increasing degree-one lift."""
    y = np.mod(y, 1)
    x = y.copy()
    coefficient = t * AMPLITUDE
    for _ in range(12):
        residual = x + coefficient / PERIOD * np.sin(PERIOD * x) - y
        step = residual / (1 + coefficient * np.cos(PERIOD * x))
        x -= step
        if np.max(np.abs(step), initial=0.0) < 2e-15:
            return x
    raise ArithmeticError("Inverse map did not reach floating-point accuracy.")


def wpt_lagrangian(x, t=1.0):
    """Return v_t(F_t(x)), given the starting particle coordinates x."""
    h = np.sqrt(2) * np.cos(PERIOD * x)
    return (h - t * K) / np.sqrt(x.shape[-1] * (1 + (t * K)**2))


def wpt_initial(x):
    """Unit-norm initial tangent field, a gradient of a periodic potential."""
    return wpt_lagrangian(x, 0.0)


def projection_input(x):
    gradient = wpt_initial(x)
    # J rotates each coordinate pair by 90 degrees. Because the potential's
    # Hessian is symmetric, div(J grad f) = trace(J Hess f) vanishes.
    rotation = np.empty_like(gradient)
    rotation[:, ::2] = -gradient[:, 1::2]
    rotation[:, 1::2] = gradient[:, ::2]
    return gradient + 0.8 * rotation


def wpt_truth(y, t=1.0):
    """Eulerian v_t at the supplied spatial points y."""
    return wpt_lagrangian(inverse_map(y, t), t)


def l2_error(predicted, truth):
    """Unsquared vector-field L2 error on the supplied integration rule."""
    return np.sqrt(np.mean(np.sum((predicted - truth)**2, axis=-1)))


def population_error(d, N, law="source"):
    """Exact L2 error of N equal advect-and-project steps at time 1.

    The default integrates the Eulerian endpoint error against the uniform
    source law as in the theorem. The target-law error uses F_1#uniform.
    """
    if d < 1 or N < 1:
        raise ValueError("Dimension and step count must be positive.")
    times = np.linspace(0.0, 1.0, N + 1)
    scalar = np.prod((1 + K**2 * times[:-1] * times[1:]) / (1 + (K * times[1:])**2))
    exact_scalar = 1 / np.sqrt(1 + K**2)
    if law == "source":
        norm = np.sqrt(1 - K**2)
    elif law == "target":
        norm = np.sqrt(1 + K**2)
    else:
        raise ValueError("Choose source or target as the integration law.")
    return abs(scalar - exact_scalar) * norm
