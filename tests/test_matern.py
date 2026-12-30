"""Unit checks for the Matérn tangent estimator, independent of any cell dataset."""

import unittest

import numpy as np
from scipy.special import gamma, kv

from src.wpt.matern import _dense_cross, project


class ProjectionTests(unittest.TestCase):
    def test_hessian_and_weighted_solve(self):
        rng = np.random.default_rng(25)
        for d in (2, 3, 5, 7, 10, 15, 20):
            with self.subTest(d=d):
                p = 19-d/2
                x, y = rng.uniform(-0.2, 0.2, (2, d))

                def kernel(a, b):
                    z = np.linalg.norm(a-b)*np.sqrt(2*p)/0.5
                    return z**p*kv(p, z)/(2**(p-1)*gamma(p))

                h = 4e-5
                e, f = np.eye(d)[:2]*h
                numeric = (kernel(x+e, y+f) - kernel(x+e, y-f) -
                           kernel(x-e, y+f) + kernel(x-e, y-f))/(4*h*h)
                cross = _dense_cross(x[None, :], y[None, :], p, 0.5)
                self.assertAlmostEqual(numeric, cross[0, 1], delta=1e-6)

                x = rng.normal(size=(20, d))
                v = rng.normal(size=x.shape)
                w = rng.uniform(0.05, 1, len(x))
                got, info = project(x, v, w, return_info=True)
                w /= w.sum()
                centers = (x - w @ x) / info["spatial_scale"]
                gram = _dense_cross(centers, centers, p, 0.5)
                diagonal = np.repeat(info["ridge"]/w, d)
                coeff = np.linalg.solve(gram + np.diag(diagonal), v.ravel())
                np.testing.assert_allclose(got.ravel(), gram @ coeff, atol=4e-11)
                np.testing.assert_allclose(project(3*x-5, 3*v, w), 3*got, atol=5e-11)

    def test_disk_and_memory_solutions_agree(self):
        rng = np.random.default_rng(67)
        x = rng.normal(size=(260, 7))
        v = rng.normal(size=x.shape)
        w = rng.uniform(0.05, 1, len(x))
        a, first = project(x, v, w, cache_mb=32, return_info=True)
        b, second = project(x, v, w, cache_mb=0, return_info=True)
        self.assertEqual(first["radial_storage"], "memory")
        self.assertEqual(second["radial_storage"], "disk")
        self.assertLess(first["relative_residual"], 2e-8)
        np.testing.assert_allclose(a, b, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
