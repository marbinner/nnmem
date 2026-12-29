"""Independent checks for projections on finite input tables."""

import unittest
import numpy as np

from experiments.below_chance import full_interaction, disallowed, task_labels, diagnostics
from experiments.label_moments import check, repetition, collision_grid
from experiments.lookup import linear_completion, projector, lookup
from experiments.algebra import labels, table, permutation


class Moments(unittest.TestCase):
    def test_affine_risk_for_dependent_observations(self):
        op = np.indices((3, 3)).sum(0) % 3
        r = check(op, "cyclic")
        self.assertEqual(r["tested_masks"], 511)
        self.assertGreater(r["dependent"], 0)
        y = np.eye(3)[op] - 1 / 3
        for mask in (np.indices((3, 3))[0] < 1, ~np.eye(3, dtype=bool)):
            w = linear_completion(mask, y[mask])
            np.testing.assert_allclose(w[mask], y[mask], atol=1e-12)
            np.testing.assert_allclose(w.sum(0), 0, atol=1e-12)
            np.testing.assert_allclose(w.sum(1), 0, atol=1e-12)

    def test_fourth_statistic(self):
        rows = list(collision_grid())
        self.assertEqual(len(rows), 12)
        self.assertTrue(
            all(r["repeat_probability"] == 1 for r in rows if r["order"] == "left")
        )
        self.assertTrue(all(r["other_cut"] == 1 for r in rows))
        self.assertEqual(repetition(labels(table(permutation("mixed")), "right")), 29 / 128)

    def test_line_constraints_and_decomposition(self):
        rng = np.random.default_rng(63)
        y = task_labels("dihedral", 17)
        f = rng.standard_normal((*y.shape, 16))
        mask = rng.random(y.shape) < 0.25
        denied = disallowed(y[mask], mask, 16)
        for idx in rng.integers(16, size=(40, 3)):
            expected = set()
            for i in range(3):
                line = list(idx)
                line[i] = slice(None)
                line = tuple(line)
                expected.update(y[line][mask[line]])
            self.assertEqual(set(np.flatnonzero(denied[tuple(idx)])), expected)
        r = diagnostics(f, y, mask, True)
        self.assertAlmostEqual(r["excluded_true"], 0.0)
        self.assertAlmostEqual(
            r["low_train_corr"] * mask.mean() + r["low_test_corr"] * (1 - mask.mean()), 0.0
        )

    def test_no_full_interaction(self):
        rng = np.random.default_rng(919)
        q = 5
        f = rng.standard_normal((q, q, 1, q)) + rng.standard_normal((1, q, q, q))
        np.testing.assert_allclose(full_interaction(f), 0.0, atol=1.0e-12)
        a = rng.standard_normal((q, q, q, q))
        mask = rng.random((q, q, q)) < 0.33
        b = projector(q, 3) @ a.reshape(-1, q)
        np.testing.assert_allclose(b.reshape(a.shape), full_interaction(a), atol=1e-12)
        f = np.zeros_like(a)
        f[mask] = a[mask]
        np.testing.assert_allclose(lookup(mask, a[mask]), full_interaction(f))
