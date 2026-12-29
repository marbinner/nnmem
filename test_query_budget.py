"""Check single-query designs, support sharpness and the finished neural panel."""

from fractions import Fraction
from itertools import combinations, permutations, product
import unittest

import numpy as np
from scipy.linalg import null_space

from experiments.panels import read_panel
from experiments.query_budget import (
    alternatives,
    batch,
    design,
    envelope,
    one_query,
    summarize,
    SIZES,
)


def projectors(q, k):
    p = np.eye(1)
    for _ in range(k):
        p = np.kron(p, np.eye(q) - 1 / q)
    return p


class Queries(unittest.TestCase):
    def test_maximum_over_supports(self):
        for q, k, sizes in ((2, 3, [1]), (3, 2, [1, 2, 4]), (4, 1, [1, 2, 3])):
            p = projectors(q, k)
            n = len(p)
            # c outside the selected support is zero. On it, (I-P)c=0.
            constraint = np.eye(n) - p
            best = 0.0
            required = {
                envelope(q, k, m)["calls"]: float(envelope(q, k, m)["leverage"])
                for m in sizes
            }
            for size in range(1, n + 1):
                for rest in combinations(range(1, n), size - 1):
                    basis = null_space(constraint[:, [0, *rest]])
                    best = max(best, float(basis[0] @ basis[0]))
                if size in required:
                    self.assertAlmostEqual(best, required[size])
                if size < 2**k:
                    self.assertAlmostEqual(best, 0.0)

    def test_all_permutations(self):
        rng = np.random.default_rng(22)
        q, k = 3, 3
        f = rng.normal(size=(q,) * k + (2,))
        h = (projectors(q, k) @ f.reshape(q**k, 2)).reshape(f.shape)
        for m in (1, 2, 4, 8):
            risk = envelope(q, k, m)
            samples = []
            for p in product(permutations(range(1, q)), repeat=k):
                weights = design(np.array(p), m)
                got = batch(f, weights)
                samples.append(got)
                np.testing.assert_allclose(got, batch(h, weights), atol=1e-12)
            np.testing.assert_allclose(np.mean(samples, axis=0), h, atol=1e-12)
            for tag, factor in (
                ("unbiased", 1.0),
                ("shrunk", 1 / (1 + float(risk["unbiased"]))),
            ):
                mse = np.mean((factor * np.array(samples) - h) ** 2) / np.mean(h**2)
                self.assertAlmostEqual(mse, float(risk[tag]))

    def test_labels_never_enter_an_estimate(self):
        rng = np.random.default_rng(441)
        x = (0, 2, 15)
        f = rng.normal(size=(16, 16, 16, 3))
        perms = alternatives(16, 3, 1, 7)
        for m in SIZES:
            weights = design(perms, m)
            calls = set()

            def predictor(u):
                self.assertNotIn(u, calls)
                calls.add(u)
                return f[u]

            single = one_query(predictor, x, 16, weights)
            self.assertEqual(len(calls), envelope(16, 3, m)["calls"])
            self.assertIn(x, calls)
            np.testing.assert_allclose(batch(f, weights)[x], single, atol=1e-13)
        self.assertEqual(envelope(16, 3, 15)["unbiased"], Fraction(427, 2048))
        self.assertEqual(envelope(16, 3, 225)["unbiased"], Fraction(7, 2048))

    def test_saved_results(self):
        rows = read_panel("query_budget.csv")
        self.assertEqual(len(rows), 2592)
        sums = list(summarize(rows))
        self.assertEqual(len(sums), 54)
        for a, b in zip(sums, read_panel("query_budget_summary.csv"), strict=True):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                if key in ("task", "design"):
                    self.assertEqual(a[key], b[key])
                else:
                    self.assertAlmostEqual(float(a[key]), float(b[key]))
            self.assertEqual(a["train"], 1)
            if a["design"] == "distinct":
                theory = envelope(16, 3, a["size"])
                self.assertEqual(theory["calls"], int(a["calls"]))
                self.assertAlmostEqual(
                    float(theory["unbiased"]), float(a["distance_prediction"])
                )
        self.assertAlmostEqual(sums[5]["accuracy"], 0.7420, places=4)
