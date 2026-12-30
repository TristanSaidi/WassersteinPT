import unittest

import numpy as np

from src.geom import log_map_gaussian
from src.pt import BrenierGaussian

from src.wpt import (
    bootstrap_sample,
    as_vector,
    param_names,
    bootstrap_ci,
    brenier_matrix,
    estimate,
    parallel_transport,
    pt_counterfactual,
    random_design,
    random_spd,
)


class GaussianTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)

    def test_brenier_matrix_pushes_covariance(self):
        rng = self.rng
        S0, S1 = random_spd(4, rng), random_spd(4, rng)
        B = brenier_matrix(S0, S1)
        assert np.allclose(B, B.T)
        assert np.linalg.eigvalsh(B)[0] > 0
        assert np.allclose(B @ S0 @ B, S1)

    def test_trivial_geodesic_leaves_tangent_unchanged(self):
        rng = self.rng
        S0 = random_spd(3, rng)
        A0 = brenier_matrix(S0, random_spd(3, rng)) - np.eye(3)
        assert np.allclose(parallel_transport(A0, S0, np.eye(3)), A0)

    def test_commuting_case_closed_form(self):
        rng = self.rng
        # Diagonal covariances: A_t = A_0 M_t^{-1}, so A_1 = A_0 Bg^{-1} and the
        # counterfactual std is s2 + s1 - s0 coordinatewise.
        s0, s1, s2 = (rng.uniform(0.5, 2.0, size=3) for _ in range(3))
        s1 = np.maximum(s1, s0 - s2 + 0.1)  # keep the counterfactual std positive
        m = rng.standard_normal((3, 3))
        cf = pt_counterfactual(m[0], np.diag(s0**2), m[1], np.diag(s1**2), m[2], np.diag(s2**2))
        assert np.allclose(cf.A, np.diag((s1 - s0) / s2), atol=1e-8)
        assert np.allclose(cf.cov, np.diag((s2 + s1 - s0) ** 2), atol=1e-8)
        assert np.allclose(cf.mean, m[2] + m[1] - m[0])

    def test_parallel_transport_preserves_norm_and_symmetry(self):
        rng = self.rng
        d = 4
        S0, S1, S2 = (random_spd(d, rng) for _ in range(3))
        A0 = brenier_matrix(S0, S1) - np.eye(d)
        Bg = brenier_matrix(S0, S2)
        ts = np.linspace(0, 1, 11)
        path = parallel_transport(A0, S0, Bg, t_eval=ts)
        assert np.allclose(path, path.transpose(0, 2, 1))
        norms = []
        for t, A in zip(ts, path):
            M = (1 - t) * np.eye(d) + t * Bg
            norms.append(np.trace(A @ M @ S0 @ M @ A))  # ||A_t (x - m_t)||^2 in L2(mu_t)
        assert np.allclose(norms, norms[0], rtol=1e-7)
        assert not np.allclose(path[-1], A0, atol=1e-3)  # the transport is non-trivial

    def test_transported_field_solves_lyapunov_equation(self):
        rng = self.rng
        # Finite-difference check of the transport ODE at an interior time.
        d, t, h = 3, 0.4, 1e-5
        S0, S1, S2 = (random_spd(d, rng) for _ in range(3))
        A0 = brenier_matrix(S0, S1) - np.eye(d)
        Bg = brenier_matrix(S0, S2)
        Am, A, Ap = parallel_transport(A0, S0, Bg, t_eval=[t - h, t, t + h])
        dA = (Ap - Am) / (2 * h)
        M_inv = np.linalg.inv((1 - t) * np.eye(d) + t * Bg)
        Q = M_inv.T @ np.linalg.inv(S0) @ M_inv
        S = (np.eye(d) - Bg) @ M_inv
        assert np.allclose(dA @ Q + Q @ dA, S.T @ A @ Q + Q @ A @ S, atol=1e-6)

    def test_counterfactual_map_pushes_treated_sample(self):
        rng = self.rng
        design = random_design(3, rng)
        cf = design.truth()
        X2 = rng.multivariate_normal(design.m2, design.S2, size=200_000)
        Y = cf.map(X2)
        assert np.allclose(Y.mean(axis=0), cf.mean, atol=0.02)
        assert np.allclose(np.cov(Y, rowvar=False), cf.cov, atol=0.05)

    def test_estimator_is_consistent(self):
        rng = self.rng
        design = random_design(2, rng)
        truth = design.truth()
        est = estimate(*design.sample(200_000, rng))
        assert np.allclose(est.A, truth.A, atol=0.03)
        assert np.allclose(est.cov, truth.cov, atol=0.05)

    def test_bootstrap_ci_is_basic_interval(self):
        rng = self.rng
        design = random_design(2, rng)
        X0, X1, X2 = design.sample(200, rng)
        theta, lower, upper, se = bootstrap_ci(X0, X1, X2, n_boot=50, level=0.95, rng=rng)
        assert theta.shape == lower.shape == upper.shape == se.shape == (len(param_names(2)),)
        assert np.allclose(theta, as_vector(estimate(X0, X1, X2)))
        assert np.all(lower < upper) and np.all(se > 0)

    def test_both_intervals_from_one_sample(self):
        design = random_design(2, self.rng)
        samples = design.sample((73, 84, 102), self.rng)
        res = bootstrap_sample(*samples, n_boot=20, rng=17)
        theta = as_vector(res.estimate)
        np.testing.assert_allclose(res.interval(.90, "percentile"), np.quantile(res.draws, [.05, .95], axis=0))
        lo, hi = res.interval(.90, "basic")
        ref = np.quantile(res.draws, [.05, .95], axis=0)
        np.testing.assert_allclose(lo, 2 * theta - ref[1])
        np.testing.assert_allclose(hi, 2 * theta - ref[0])
        flat = bootstrap_ci(*samples, 20, .90, 17)
        np.testing.assert_allclose(flat, (theta, lo, hi, res.draws.std(axis=0, ddof=1)))
        self.assertEqual(param_names(2), ["a[1]", "a[2]", "A[1,1]", "A[1,2]", "A[2,2]",
                                         "mean[1]", "mean[2]", "cov[1,1]", "cov[1,2]", "cov[2,2]"])
        self.assertTrue(np.all(res.draws.std(axis=0) > 0))

    def test_notebook_and_inference_solvers(self):
        design = random_design(3, self.rng)
        base = design.m0, design.S0
        tangent = BrenierGaussian(*base, *log_map_gaussian(*base, design.m1, design.S1))
        direction = BrenierGaussian(*base, *log_map_gaussian(*base, design.m2, design.S2))
        truth = design.truth()
        path, shifts = tangent.parallel_transport(direction, 9, method="dop853")
        np.testing.assert_allclose(path[-1], truth.A, atol=1e-10)
        np.testing.assert_allclose(shifts[-1], truth.a)
        euler, _ = tangent.parallel_transport(direction, 500)
        np.testing.assert_allclose(euler[-1], truth.A, atol=1e-3)

    def test_invalid_bootstrap_inputs(self):
        x = self.rng.normal(size=(40, 2))
        for invalid in ({"n_boot": 1}, {"level": 1}, {"method": "unknown"}):
            with self.assertRaises(ValueError):
                bootstrap_ci(x, x, x, **invalid)
        with self.assertRaises(ValueError):
            estimate(x, x[:2], x)
        with self.assertRaises(ValueError):
            estimate(x, x[:, :1], x)
        with self.assertRaises(ValueError):
            estimate(x, np.zeros_like(x), x)
