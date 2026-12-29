"""Independent checks of the local score estimator and the neural summary."""

from itertools import permutations, product
from unittest import TestCase, skipUnless
from importlib.util import find_spec

import numpy as np

from experiments.below_chance import full_interaction
from experiments.panels import read_panel
from experiments.references import difference, estimates, fit, query, references, summarize


class Estimator(TestCase):
    def test_formula_at_every_input(self):
        rng = np.random.default_rng(101)
        q = 4
        f = rng.normal(size=(q, q, q, 2))
        iid, balanced = references(q, 7)
        expected = dict(estimates(f, iid, balanced))
        for name, anchors in [("balanced4", balanced), ("iid4", iid[:4])]:
            for x in np.ndindex(f.shape[:3]):
                calls = []

                def oracle(u):
                    calls.append(tuple(u))
                    return f[u]

                actual = query(oracle, x, anchors)
                np.testing.assert_allclose(actual, expected[name][x], atol=1.0e-13)
                self.assertEqual(len(calls), 1 + 7 * len(anchors))
                self.assertTrue(
                    all(
                        any(all(u[j] in (x[j], a[j]) for j in range(3)) for a in anchors)
                        for u in calls
                    )
                )

    def test_variance_and_cancellation(self):
        q = 3
        rng = np.random.default_rng(402)
        for k in (1, 2, 3):
            f = rng.normal(size=(q,) * k + (4,))
            h = f.copy()
            for j in range(k):
                h -= h.mean(axis=j, keepdims=True)
            if k == 3:
                np.testing.assert_allclose(h, full_interaction(f), atol=1.0e-12)
            samples = {a: difference(f, a) for a in np.ndindex(f.shape[:-1])}
            for a, v in samples.items():
                np.testing.assert_allclose(v, difference(h, a), atol=4e-15)
            np.testing.assert_allclose(np.mean(list(samples.values()), axis=0), h, atol=1e-13)

            def relative_mse(y):
                return np.sum((y - h) ** 2) / np.sum(h**2)

            self.assertAlmostEqual(
                np.mean([relative_mse(y) for y in samples.values()]), 2**k - 1
            )
            grid = product(permutations(range(q)), repeat=k)
            losses = [
                relative_mse(sum(samples[a] for a in zip(*columns)) / q) for columns in grid
            ]
            self.assertAlmostEqual(
                np.mean(losses), (2**k + (q - 1) * (1 - 1 / (q - 1)) ** k) / q - 1
            )

    def test_balanced_summary(self):
        rows = read_panel("references.csv")
        self.assertEqual(len(rows), 432)
        self.assertTrue(all(0 < int(r["first_perfect"]) <= 600 for r in rows))
        recomputed = list(summarize(rows))
        stored = read_panel("references_summary.csv")
        self.assertEqual(len(stored), 36)
        for a, b in zip(recomputed, stored, strict=True):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                if isinstance(a[key], str):
                    self.assertEqual(a[key], b[key])
                else:
                    self.assertAlmostEqual(a[key], float(b[key]))
        self.assertEqual(sum(r["balanced_wins"] for r in recomputed), 431)
        self.assertEqual(sum(r["perfect"] for r in recomputed), 432)
        self.assertAlmostEqual(recomputed[0]["balanced16_acc"], 0.713623046875)

    @skipUnless(find_spec("torch"), "optional CPU PyTorch")
    def test_repeated_runs(self):
        q = 3
        rows = np.indices((q,) * 3).reshape(3, -1).T
        mask = (rows.sum(-1) % 2 == 0).reshape((q,) * 3)
        y = rows.sum(-1) % q
        for model in ("relu", "biased", "gelu", "sgd", "deep", "attention"):
            y_hidden = y.copy()
            y_hidden[~mask.ravel()] = (y_hidden[~mask.ravel()] + 1) % q
            a = fit(model, 18, rows, y[mask.ravel()], mask, steps=3)
            b = fit(model, 18, rows, y_hidden[mask.ravel()], mask, steps=3)
            self.assertEqual(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
