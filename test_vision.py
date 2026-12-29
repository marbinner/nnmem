"""No images are downloaded by these tests. PyTorch is needed only for training."""

import importlib.util
import unittest
from itertools import product

import numpy as np

from experiments.vision_grid import settings, summary
from experiments.panels import check_keys, read_panel


class VisionData(unittest.TestCase):
    def test_sizes_and_development_results(self):
        for name, archs in (("mlp", 4), ("cnn", 2)):
            plan = list(settings(name, "confirm"))
            self.assertEqual(len(plan), 16 * archs * 3 * 2 * 2 * 2 * 4)
            self.assertEqual({cfg["seed"] for cfg in plan}, set(range(10000, 10016)))
            self.assertTrue(
                all(r["mode"] == "inputs" for r in plan if r["objective"] == "ce")
            )
            dev = list(settings(name, "dev"))
            rows = read_panel(f"vision_dev_{name}.csv")
            check_keys(rows, dev, 1)
            summaries = list(summary(rows))
            self.assertEqual(len(summaries), archs * 2 * 2 * 2 * 2 * 3 * 4)
            self.assertEqual(
                [r["median_paired_ratio"] for r in summaries],
                [
                    float(r["median_paired_ratio"])
                    for r in read_panel(f"vision_dev_{name}_summary.csv")
                ],
            )
            self.assertTrue(
                all(r["wins_b"] + r["ties"] + r["wins_a"] == 6 for r in summaries)
            )

    def test_censoring(self):
        rows = read_panel("vision_dev_mlp.csv")[:4]
        rows[0]["loss_epoch"] = "-1"
        rows[1]["loss_epoch"] = "20"
        row = next(summary(rows))
        self.assertEqual(row["no_hit_a"], 1)
        self.assertEqual(row["median_paired_ratio"], 121 / 20)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional CPU PyTorch")
class SignChecks(unittest.TestCase):
    def test_invariants(self):
        from experiments.sign_vision import prepare, gram, parity_parts

        rng = np.random.default_rng(7)
        x = rng.random((16, 1, 8, 8))
        y = rng.choice([-1.0, 1.0], 16)
        for preproc, move in product(
            ("raw", "center"), ("original", "maxcut", "mincut", "random")
        ):
            base, by = prepare(x, y, 12, "original", preproc)
            altered, ay = prepare(x, y, 12, move, preproc)
            xa = np.c_[altered.reshape(len(y), -1), ay]
            xb = np.c_[base.reshape(len(y), -1), by]
            np.testing.assert_allclose(xa.T @ xa, xb.T @ xb, atol=1e-10)
            np.testing.assert_array_equal(
                prepare(x, y, 12, move, preproc, mode="inputs")[1], y
            )
            if move in ("maxcut", "mincut"):
                r, _ = prepare(x, y, 12, "random", preproc)

                def energy(z):
                    o, e = parity_parts(gram(z))
                    return np.sum((o + e) ** 2)

                direction = 1 if move == "mincut" else -1
                self.assertGreaterEqual(direction * (energy(altered) - energy(r)), -1e-7)

    def test_odd_predictions(self):
        import torch
        from experiments.sign_vision import model

        net = model("tanh_1_no", (1, 8, 8), 1)
        x = torch.randn((5, 1, 8, 8))
        torch.testing.assert_close(net(x), -net(-x))
