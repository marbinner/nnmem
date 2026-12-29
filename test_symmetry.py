import unittest
from symmetry import COSINES, datasets, evaluate, init, LR, WIDTH
import numpy as np


class SymmetryTests(unittest.TestCase):
    def test_joint_second_moments(self):
        for rho in COSINES:
            a, b = [np.column_stack(pair) for pair in datasets(12, rho)]
            np.testing.assert_array_equal(a.T @ a, b.T @ b)
            np.testing.assert_allclose(a[:32, :-1] @ a[32:, :-1].T, rho * np.eye(32), atol=1e-13)

    def test_tanh_trajectory(self):
        first, second = datasets(44, .99)
        w, a = init(44, 64, WIDTH)
        for _ in range(40):
            loss, gw, ga = evaluate(*first, w, a, 'tanh')
            loss2, gw2, ga2 = evaluate(*second, w, a, 'tanh')
            self.assertEqual(loss, loss2)
            np.testing.assert_array_equal(gw, gw2)
            np.testing.assert_array_equal(ga, ga2)
            w -= LR * gw
            a -= LR * ga

    def test_positive_and_negative_controls(self):
        first, second = datasets(42, .9)
        w, a = init(42, 64, WIDTH)
        for activation in ('relu', 'shifted_tanh'):
            g1 = evaluate(*first, w, a, activation)[1]
            g2 = evaluate(*second, w, a, activation)[1]
            self.assertGreater(np.linalg.norm(g1 - g2), .01)
