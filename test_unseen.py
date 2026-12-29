"""Verify algebra, mask independence and the unseen-only projection."""

import unittest
from itertools import product
import numpy as np

from experiments.algebra import latin, labels
from experiments.operations import TASKS, GROUPS, binary, answers, rename, signed_units
from experiments.table_fit import TableConfig, train, train_mask
from experiments.unseen import Constraints, STEPS, summary
from experiments.panels import read_panel


class UnseenTests(unittest.TestCase):
    def test_structures(self):
        for task in TASKS:
            y = rename(answers(task, 7200), 7200)
            np.testing.assert_array_equal(np.bincount(y.ravel()), np.full(16, 256))
            self.assertEqual(latin(y), task != "random")
            if task != "random":
                t = binary(task)
                self.assertEqual(
                    np.array_equal(labels(t, "left"), labels(t, "right")), task in GROUPS
                )
        octo = signed_units(8)
        quat = signed_units(4)
        idx = [0, 1, 2, 3, 8, 9, 10, 11]
        np.testing.assert_array_equal(octo[np.ix_(idx, idx)], np.array(idx)[quat])
        self.assertEqual(quat[1, 2], 3)
        self.assertEqual(quat[2, 1], 7)
        # The octonion unit loop satisfies a Moufang identity.
        a, b, c = np.ogrid[:16, :16, :16]
        np.testing.assert_array_equal(
            octo[octo[a, b], octo[c, a]], octo[octo[a, octo[b, c]], a]
        )

    def test_implicit_projection(self):
        rng = np.random.default_rng(123)
        for q in (2, 3, 4):
            c = np.eye(q) - np.ones((q, q)) / q
            p = np.kron(c, np.kron(c, c))
            for m in (1, q, q**3 // 2, q**3 - 1):
                mask = rng.permutation(q**3).reshape((q,) * 3) < m
                con = Constraints(mask)
                x = rng.normal(size=mask.shape + (q,))
                selected = mask.ravel()
                b = (
                    p[:, selected]
                    @ np.linalg.pinv(p[np.ix_(selected, selected)])
                    @ p[selected]
                )
                n = p - b
                result = con.residual(x[~mask])
                np.testing.assert_allclose(
                    result.reshape(-1, q), n @ x.reshape(-1, q), atol=1e-11
                )
                np.testing.assert_allclose(result[mask], 0, atol=1e-11)
                for axis in range(3):
                    np.testing.assert_allclose(result.sum(axis), 0, atol=1e-11)
                np.testing.assert_allclose(con.residual(result[~mask]), result, atol=1e-11)
                raw = con.transforms(x, np.zeros_like(x))["residual"]
                x[mask] = rng.normal(size=x[mask].shape) * 1e6
                y = con.transforms(x, rng.normal(size=x.shape))["residual"]
                np.testing.assert_array_equal(raw, y)

    def test_changing_test_labels_leaves_learning_unchanged(self):
        q = 4
        y = np.indices((q, q, q)).sum(0) % q
        cfg = TableConfig("placeholder", "left", "relu", 16, 31, 0.25, 15, objective="ce")
        mask = train_mask(cfg, q)
        snapshots = []
        for v in (y, (y + ~mask) % q):
            states = {}
            train(cfg, values=v, checkpoints=(0, 1, 8, 15), observer=states.__setitem__)
            snapshots.append(states)
        for i in (0, 1, 8, 15):
            np.testing.assert_array_equal(snapshots[0][i], snapshots[1][i])

    def test_panel_summary(self):
        records = list(summary(read_panel("unseen.csv")))
        self.assertEqual(
            set((r["task"], r["step"]) for r in records), set(product(TASKS, STEPS))
        )
        for r, public in zip(records, read_panel("unseen_summary.csv"), strict=True):
            for k, v in r.items():
                if k == "task":
                    self.assertEqual(v, public[k])
                else:
                    self.assertAlmostEqual(v, float(public[k]))
            if r["step"] == 600:
                self.assertEqual(r["raw_train_acc"], 1)
                if r["task"] != "random":
                    self.assertEqual(r["positive"], 12)
