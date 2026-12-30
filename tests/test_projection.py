"""The empirical transport API uses weighted random-feature RKHS projection."""

import unittest
from unittest.mock import patch

import numpy as np

from src.pt import EmpiricalMeasure, W2EuclideanTangent, project_tan, project_tan_rkhs


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.mu = EmpiricalMeasure(rng.normal(size=(30, 3)), rng.random(30))
        self.tangent = W2EuclideanTangent(self.mu, vels=rng.normal(size=(30, 3)))

    def test_weighted_gradient_fit(self):
        projected, model = project_tan(self.tangent, n_rff=24, seed=4, return_projector=True)
        jac = -model.feature_jacobian_terms(self.mu.locs)[:, None, :] * model.Omega.T
        features = jac.reshape(-1, 24)
        weights = np.repeat(self.mu.weights, 3)
        gram = features.T @ (weights[:, None] * features) + (1e-4 + 1e-10) * np.eye(24)
        beta = np.linalg.solve(gram, features.T @ (weights * self.tangent.vels.ravel()))
        np.testing.assert_allclose(projected.vels.ravel(), features @ beta, atol=1e-10)
        self.assertIs(projected.src_measure, self.mu)

    def test_transport_projection_and_unprojected_path(self):
        stationary = W2EuclideanTangent(self.mu, vels=np.zeros_like(self.mu.locs))
        options = {"n_rff": 32, "seed": 42, "sigma": 1.5}
        with patch("src.pt.wasserstein_logmap", return_value=stationary):
            projected = self.tangent.parallel_transport(self.mu, self.mu, project=True, project_args=options)
            raw = self.tangent.parallel_transport(self.mu, self.mu, project=False)
        direct = project_tan_rkhs(raw, **options)
        np.testing.assert_allclose(projected.vels, direct.vels)
        self.assertFalse(np.allclose(raw.vels, projected.vels))
