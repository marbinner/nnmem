"""Full-grid checks of sign ambiguity, the reciprocal family, and stability."""

import unittest

import numpy as np
from experiments.algebra import permutation, table, labels
from experiments.roots import (
    apply_twice,
    candidate,
    parts,
    projected_blocks,
    review,
    stability,
    support,
)


class RootTests(unittest.TestCase):
    def test_bipartite_root(self):
        p = np.array([0, 2, 1, 3])
        self.assertEqual([b for _, _, b in parts(support(p))], [True, False])
        for value in (0.25, 1.0, 8.0, -4.0):
            for zero_mass in (True, False):
                y = candidate(p, [value, 1 / value, -1.0], zero_mass)
                target = np.eye(4)[labels(table(p), "right")]
                np.testing.assert_allclose(apply_twice(y, True), target, atol=1e-12)
                if abs(value) != 1:
                    self.assertGreater(np.linalg.norm(apply_twice(y) - target), 1e-5)

    def test_root_counts(self):
        row = review(permutation("mixed"))
        self.assertEqual(row["left_signs"], 32768)
        self.assertEqual(row["left_symbols"], 16)
        self.assertEqual(row["right_signs"], 2)
        self.assertEqual(row["right_symbols"], 1)
        self.assertEqual(row["right_free_scales"], 0)

    def test_stability(self):
        rng = np.random.default_rng(163)
        for q in (4, 8, 16):
            p = rng.permutation(q)
            signs = rng.choice([-1, 1], q - 1)
            ideal = candidate(p, signs)
            target = np.eye(q)[labels(table(p), "left")]
            for sigma in (0.0, 0.0003, 0.001, 0.003, 0.008, 0.015):
                h = rng.standard_normal((q,) * 3)
                h -= h.mean(0, keepdims=True)
                h -= h.mean(2, keepdims=True)
                y = ideal + h * sigma
                result = stability(projected_blocks(y, p))
                eps2 = np.sum((apply_twice(y) - target) ** 2) / (q * q)
                self.assertAlmostEqual(eps2, result["epsilon"] ** 2, places=10)
                distance = np.sum((y - ideal) ** 2) / q
                self.assertAlmostEqual(result["distance"], distance, places=10)
                if result["bound"] is not None:
                    self.assertLessEqual(result["distance"], result["bound"] + 1e-12)
                    self.assertLessEqual(result["off"], result["off_bound"] + 1e-12)

    def test_one_flip_barrier(self):
        p = permutation("mixed")
        for b in np.linspace(-1.0, 1.0, 11):
            y = candidate(p, np.r_[b, np.ones(14)])
            eps = stability(projected_blocks(y, p))["epsilon"]
            self.assertAlmostEqual(eps, 1 - b * b, places=10)
