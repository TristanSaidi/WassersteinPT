"""Plug-in estimation and entrywise bootstrap inference for Gaussian WPT."""

from dataclasses import dataclass

import numpy as np

from .gaussian import Counterfactual, pt_counterfactual


def _check_interval(level, method):
    if not 0 < level < 1:
        raise ValueError("level must be between zero and one")
    if method not in ("basic", "percentile"):
        raise ValueError("method must be 'basic' or 'percentile'")


def _samples(X0, X1, X2):
    samples = tuple(np.asarray(x, dtype=float) for x in (X0, X1, X2))
    for x in samples:
        if x.ndim != 2 or not x.shape[1] or x.shape[1] != samples[0].shape[1]:
            raise ValueError("Expected three (n_j, d) samples with a common dimension")
        if len(x) <= x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Each sample must have more than d rows and be finite")
    return samples


def _estimate(samples, **ode_kwargs):
    args = []
    for x in samples:
        args.extend((x.mean(axis=0), np.atleast_2d(np.cov(x, rowvar=False))))
    return pt_counterfactual(*args, **ode_kwargs)


def estimate(X0, X1, X2, **ode_kwargs) -> Counterfactual:
    """Fit from control at times 0 and 1 and treated at time 0, in that order."""
    return _estimate(_samples(X0, X1, X2), **ode_kwargs)


def param_names(d: int) -> list[str]:
    """One-based scalar names in the order returned by as_vector."""
    vector = [f"[{i + 1}]" for i in range(d)]
    matrix = [f"[{i + 1},{j + 1}]" for i, j in zip(*np.triu_indices(d))]
    return [name + suffix for name, indices in
            (("a", vector), ("A", matrix), ("mean", vector), ("cov", matrix))
            for suffix in indices]


def as_vector(cf: Counterfactual) -> np.ndarray:
    """Stack translation, linear tangent, mean and covariance, omitting duplicates."""
    upper = np.triu_indices(len(cf.a))
    return np.concatenate([cf.a, cf.A[upper], cf.mean, cf.cov[upper]])


@dataclass(frozen=True)
class BootstrapSample:
    """One set of independent within-group resamples, reusable across levels."""

    estimate: Counterfactual
    draws: np.ndarray  # (n_boot, d * (d + 3))

    def interval(self, level=0.95, method="basic"):
        """Entrywise bounds in param_names order."""
        _check_interval(level, method)
        tail = (1 - level) / 2
        lo, hi = np.quantile(self.draws, [tail, 1 - tail], axis=0)
        if method == "percentile":
            return lo, hi
        theta = as_vector(self.estimate)
        return 2 * theta - hi, 2 * theta - lo


def bootstrap_sample(X0, X1, X2, n_boot=1000, rng=None, *, rtol=1e-8, atol=1e-10):
    """Resample each group independently, keeping its original sample size."""
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 2:
        raise ValueError("n_boot must be at least two for a sample standard error")
    samples = _samples(X0, X1, X2)
    fitted = _estimate(samples)
    rng = np.random.default_rng(rng)
    draws = np.empty((n_boot, as_vector(fitted).size))
    for b in range(n_boot):
        resampled = []
        for x in samples:
            indices = rng.integers(len(x), size=len(x))
            if np.count_nonzero(np.bincount(indices)) <= x.shape[1]:
                raise ValueError(f"Bootstrap draw {b + 1} has too few distinct rows for a full-rank covariance")
            resampled.append(x[indices])
        draws[b] = as_vector(_estimate(resampled, rtol=rtol, atol=atol))
    return BootstrapSample(fitted, draws)


def bootstrap_ci(X0, X1, X2, n_boot=1000, level=0.95, rng=None, *, method="basic"):
    """Return estimate, lower limit, upper limit and bootstrap SE as vectors."""
    _check_interval(level, method)
    sample = bootstrap_sample(X0, X1, X2, n_boot, rng)
    lo, hi = sample.interval(level, method)
    return as_vector(sample.estimate), lo, hi, sample.draws.std(axis=0, ddof=1)
