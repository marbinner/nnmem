"""Gaussian quadrature checks of the moments in studies/multi-index.md."""
from itertools import product
import unittest
import numpy as np


class MultiIndexTests(unittest.TestCase):
    def test_rotated_subspaces(self):
        # Three-point Gaussian quadrature integrates through degree five per axis.
        nodes = np.array([-np.sqrt(3.), 0., np.sqrt(3.)])
        masses = np.array([1/6, 2/3, 1/6])
        rng = np.random.default_rng(73)
        for rank in [2, 3, 4, 5]:
            q, _ = np.linalg.qr(rng.normal(size=(8, rank)))
            u, v = q[:, 0], q[:, 1]
            P = q @ q.T
            idx = np.array(list(product(range(3), repeat=rank)))
            X = nodes[idx] @ q.T
            prob = masses[idx].prod(axis=1)
            first, second = X @ u, (X @ u)*(X @ v)
            centered = np.einsum('bi,bj->bij', X, X) - P
            np.testing.assert_allclose((prob*first) @ X, u, atol=1e-13)
            np.testing.assert_allclose((prob*second) @ X, 0., atol=1e-13)
            observed = np.einsum('b,bij->ij', prob*second, centered)
            np.testing.assert_allclose(observed, np.outer(u,v) + np.outer(v,u), atol=1e-13)
            expected_sq_norm = prob @ (centered**2).sum(axis=(1, 2))
            self.assertAlmostEqual(expected_sq_norm, rank*(rank+1))
