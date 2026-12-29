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

    def test_complete_mlp_confirmation_and_followup(self):
        from experiments.vision_extend import check

        rows = read_panel("vision_confirm_mlp.csv")
        check_keys(rows, list(settings("mlp", "confirm")), 1)
        extended = read_panel("vision_extend.csv")
        check(extended)
        for samples, name in ((rows, "vision_confirm_mlp"), (extended, "vision_extend")):
            table = read_panel(name + "_summary.csv")
            for recomputed, stored in zip(summary(samples), table, strict=True):
                self.assertEqual({k: str(v) for k, v in recomputed.items()}, stored)

        def paired():
            for i in range(0, len(rows), 4):
                a, b = rows[i : i + 2]
                self.assertEqual(a["transform"], "original")
                self.assertEqual(b["transform"], "random")
                yield a, b

        control = [
            (a, b)
            for a, b in paired()
            if a["objective"] == "bce" and a["arch"] == "tanh_1_no"
        ]
        self.assertEqual(len(control), 192)
        self.assertEqual(
            [a["seed"] for a, b in control if a["loss_epoch"] != b["loss_epoch"]], ["10015"]
        )
        primary = [
            (a, b)
            for a, b in paired()
            if (a["arch"], a["optimizer"], a["objective"], a["preprocessing"])
            == ("relu_1_bias", "adam", "ce", "raw")
        ]
        self.assertEqual(len(primary), 48)
        self.assertTrue(
            all(
                0
                < int(b["loss_epoch"])
                < (int(a["loss_epoch"]) if int(a["loss_epoch"]) > 0 else 121)
                for a, b in primary
            )
        )
        self.assertTrue(
            all(int(r["loss_epoch"]) > 0 and int(r["perfect_epoch"]) > 0 for r in extended)
        )

    def test_symmetric_numerical_replay(self):
        rows = read_panel("odd_replay.csv")
        for form, precision in product(("margin", "bce"), ("float32", "float64")):
            g = [r for r in rows if r["loss_form"] == form and r["precision"] == precision]
            self.assertEqual([int(r["step"]) for r in g], [0, 1, 2, 3, *range(4, 481, 4)])
            for key in (
                "max_margin_difference",
                "max_weight_difference",
                "max_gradient_difference",
            ):
                errors = np.array([float(r[key]) for r in g])
                self.assertEqual(errors[0], 0)
                if form == "margin":
                    self.assertTrue((errors == 0).all())
                else:
                    self.assertGreater(errors[1], 0.0)
                    self.assertGreater(errors.max(), 0.01)
        ordinary = [
            r for r in rows if r["loss_form"] == "bce" and r["precision"] == "float32"
        ]
        for tag, num in (("original", 112), ("signed", 80)):
            self.assertEqual(
                next(int(r["step"]) // 4 for r in ordinary if float(r[tag + "_loss"]) <= 0.1),
                num,
            )

    def test_convolutional_prefix(self):
        rows = read_panel("vision_confirm_cnn.csv")
        check_keys(rows, list(settings("cnn", "confirm")), 1, allow_prefix=True)
        complete = [r for r in rows if r["dataset"] == "fashion"]
        self.assertEqual(len(complete), 1024)
        saved = read_panel("vision_confirm_cnn_fashion_summary.csv")
        for a, b in zip(summary(complete), saved, strict=True):
            self.assertEqual({k: str(v) for k, v in a.items()}, b)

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


class NumericalIntervention(unittest.TestCase):
    def test_first_minibatch(self):
        from experiments.first_batch import summarize

        rows = read_panel("first_batch.csv")
        self.assertEqual(len(rows), 7808)
        pairs = list(summarize(rows))
        for a, b in zip(pairs, read_panel("first_batch_summary.csv"), strict=True):
            self.assertEqual({k: str(v) for k, v in a.items()}, b)
            if a["first_loss"] == "margin":
                self.assertEqual(a["peak"], 0.0)
            elif a["preprocessing"] == "center":
                self.assertLess(a["peak"], 4e-6)
            else:
                self.assertGreater(a["peak"], 0.1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional CPU PyTorch")
    def test_only_one_batch_can_change(self):
        from experiments.first_batch import trial

        rng = np.random.default_rng(8)
        x = rng.normal(size=(16, 1, 3, 3))
        y = rng.choice([-1.0, 1.0], len(x))
        # Find the rows that would be seen in the first batch and keep those fixed.
        import torch

        seed = 6
        first = torch.randperm(len(x), generator=torch.Generator().manual_seed(72000 + seed))[
            :4
        ].numpy()
        xp = -x
        yp = -y
        xp[first] = x[first]
        yp[first] = y[first]
        rows = list(trial(x, y, xp, yp, seed, "float32", "bce", steps=(0, 1, 4, 8, 12)))
        for r in rows:
            for k in ("margin", "momentum", "weight"):
                self.assertEqual(r[k], 0.0)
