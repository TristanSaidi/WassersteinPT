"""Small numerical checks for the compiled transport package."""
import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.wpt import empirical_wpt, project, transport
from src.wpt.sweep_kernel import gradient_matrix


class TransportTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(814)
        self.x = rng.uniform(-0.55, 0.55, (24, 2))
        self.y = rng.uniform(-0.55, 0.55, (24, 2))
        self.v = rng.normal(size=self.x.shape)

    def test_projection_matches_dense_kernel(self):
        ridge = 0.04
        gram = gradient_matrix(self.x, self.x, 18, 0.5)
        gram.flat[::len(gram)+1] += len(self.x) * ridge
        alpha = np.linalg.solve(gram, self.v.ravel())
        expected = gradient_matrix(self.y, self.x, 18, 0.5) @ alpha
        field = project(self.x, self.v, ridge=ridge, threads=1)
        np.testing.assert_allclose(field(self.y).ravel(), expected, atol=2e-5)

    def test_single_step_transfers_one_velocity_per_target(self):
        for periodic in (False, True):
            with self.subTest(periodic=periodic):
                delta = self.x[:, None, :] - self.y[None, :, :]
                if periodic:
                    delta -= np.rint(delta)
                costs = np.sum(delta**2, axis=2)
                source, targets = linear_sum_assignment(costs)
                velocities = self.v[source[targets.argsort()]]
                ridge = 0.1 * len(self.x) ** (-36 / 38)
                ref = project(self.y, velocities, ridge=ridge, periodic=periodic, threads=1)
                field = empirical_wpt(self.x, self.y, self.v, periodic=periodic,
                                      rng=7, steps=1, threads=1)
                np.testing.assert_allclose(field(self.x), ref(self.x), atol=5e-5)

    def test_auction_matches_dense_optimum(self):
        # More targets than the initial shortlist and an incomplete final tile.
        rng = np.random.default_rng(314)
        for d in transport.DIMS:
            for periodic in (False, True):
                with self.subTest(d=d, periodic=periodic):
                    x, y = rng.random((2, 521 if d == 2 else 97, d))
                    if not periodic:
                        x, y = x / np.sqrt(d), y / np.sqrt(d)
                    delta = x[:, None, :] - y[None, :, :]
                    if periodic:
                        delta -= np.rint(delta)
                    cost = np.sum(delta**2, axis=2)
                    sources, targets = linear_sum_assignment(cost)
                    permutation, gap = transport._coupling(
                        x, y, periodic, transport.HERE / "assignment.so", threads=1)
                    np.testing.assert_array_equal(np.sort(permutation), np.arange(len(x)))
                    self.assertTrue(0 <= gap < 3e-12)
                    self.assertAlmostEqual(cost[permutation, np.arange(len(x))].mean(),
                                           cost[sources, targets].mean(), delta=3e-12)

    def test_periodic_callable_and_array_agree(self):
        def velocity(points):
            return np.cos(2 * np.pi * points)

        options = dict(periodic=True, steps=3, rng=14, threads=1)
        a = empirical_wpt(self.x, self.y, velocity, **options)
        b = empirical_wpt(self.x, self.y, velocity(self.x), **options)
        np.testing.assert_allclose(a(self.y), b(self.y + 1), atol=1e-8)

    def test_zero_field(self):
        field = empirical_wpt(self.x, self.y, np.zeros_like(self.x), rng=1, threads=1)
        np.testing.assert_array_equal(field(self.y), np.zeros_like(self.y))

    def test_invalid_points_and_weights(self):
        with self.assertRaises(ValueError):
            project(self.x + 2, self.v)
        with self.assertRaises(ValueError):
            empirical_wpt(self.x, self.y[1:], self.v)
        with self.assertRaisesRegex(ValueError, "equal sample sizes"):
            empirical_wpt(self.x, self.y[::2], self.v)


if __name__ == "__main__":
    unittest.main()
