import unittest
from scalar_code import check, enumerate_labels
import numpy as np


class ScalarCodeTests(unittest.TestCase):
    def test_all_labels(self):
        for k in range(1, 13):
            r = check(k)
            self.assertEqual(r['distinct_weights'], 2**k)
            self.assertAlmostEqual(r['predicted_radius'], r['observed_radius'], places=13)
            self.assertAlmostEqual(r['predicted_mse'], r['observed_mse'], places=13)

    def test_other_normalized_designs(self):
        rng = np.random.default_rng(17)
        for k in range(2, 10):
            x = rng.standard_normal((k, 32))
            x /= np.linalg.norm(x, axis=0)
            codes = np.sort(enumerate_labels(k) @ x, axis=0)
            radii = np.diff(codes, axis=0).min(axis=0) / 2
            self.assertTrue(np.all(radii <= check(k)['predicted_radius'] + 1e-12))
