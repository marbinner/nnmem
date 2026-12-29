"""Validation for the training and evaluation swaps in Study 07e."""

from importlib.util import find_spec
import unittest

import numpy as np

from experiments.activation import ARCHITECTURES, SCALES, snapshots, summary
from experiments.panels import read_panel


class Swaps(unittest.TestCase):
    def test_all_reports(self):
        rows = read_panel("activation.csv")
        table = list(summary(rows))
        self.assertEqual((len(rows), len(table)), (1836, 153))
        for a, b in zip(table, read_panel("activation_summary.csv"), strict=True):
            self.assertEqual(a.keys(), b.keys())
            for key, value in a.items():
                if key in ("trained", "evaluated"):
                    self.assertEqual(value, b[key])
                else:
                    self.assertAlmostEqual(value, float(b[key]))
        fitted = [
            r for r in rows if r["trained"] == r["evaluated"] and int(r["step"]) == 4800
        ]
        self.assertEqual(len(fitted), 60)
        self.assertEqual(max(int(r["first_perfect"]) for r in fitted), 106)
        self.assertTrue(all(float(r["train_acc"]) == 1 for r in fitted))
        for seed in range(7400, 7412):
            for evaluation in SCALES:
                # At initialization each column should be identical across trained models.
                column = [
                    r
                    for r in rows
                    if int(r["step"]) == 0
                    and int(r["seed"]) == seed
                    and r["evaluated"] == evaluation
                ]
                self.assertEqual(len(column), 4)
                for key in ("ce", "residual_alignment", "projected_power"):
                    self.assertEqual(len({r[key] for r in column}), 1)

    @unittest.skipUnless(find_spec("torch"), "optional CPU PyTorch")
    def test_endpoint_training(self):
        from experiments.references import fit

        q = 4
        rows = np.indices((q,) * 3).reshape(3, -1).T
        mask = (rows.sum(1) % 3 == 0).reshape((q,) * 3)
        labels = rows.sum(1)[mask.ravel()] % q
        for name in ARCHITECTURES:
            outputs = list(snapshots(name, 23, mask, labels, steps=(0, 2, 5)))
            if name in ("gelu", "relu", "deep"):
                actual = next(z for step, _, ev, z in outputs if step == 5 and ev == name)
                first, ref = fit(
                    "biased" if name == "relu" else name, 23, rows, labels, mask, steps=5
                )
                np.testing.assert_array_equal(actual, ref)
                self.assertEqual(first, outputs[-1][1])
