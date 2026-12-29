import unittest
import numpy as np
from exact_pairs import RATES, COSINES, features, predict, sample, train, sweep


class ExactPairs(unittest.TestCase):
    def test_geometry(self):
        for r in COSINES:
            for sign in (-1, 1):
                x, y = sample(8, r, sign)
                self.assertEqual(y.prod(), sign)
                for p in (1, 2):
                    phi = features(x, p)
                    expected = np.array([[1, r**p], [r**p, 1]])
                    np.testing.assert_allclose(phi @ phi.T, expected, atol=1e-14)

    def test_zero_mode_and_one_step(self):
        for p in (1, 2):
            self.assertIsNone(predict(1., -1, p, .2))
            self.assertEqual(predict(1., 1, p, .5), 1)
            for rate in RATES:
                x, y = sample(2, 1., -1)
                self.assertIsNone(train(features(x, p), y, rate, budget=40))

    def test_reversal(self):
        steps = lambda s, p, rate: predict(.8, s, p, rate)
        self.assertLess(steps(1, 1, .05), steps(1, 2, .05))
        self.assertGreater(steps(-1, 1, .05), steps(-1, 2, .05))
        self.assertGreater(steps(1, 1, .9), steps(1, 2, .9))

    def test_weights_against_formula(self):
        for row in sweep(seeds=(31,)):
            self.assertEqual(row['predicted_steps'], row['measured_steps'], row)
