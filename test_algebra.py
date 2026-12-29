"""Independent checks on composition tasks, algebraic solutions and gradients."""

from dataclasses import replace
from itertools import product
import unittest
import numpy as np

from experiments.algebra import (
    FAMILIES,
    permutation,
    table,
    labels,
    spectrum,
    exact_summary,
    factors,
    cube,
    polynomial,
    target,
    best_error,
)
from experiments.table_fit import MODELS, TableConfig, initialize, train_mask, train


class Algebra(unittest.TestCase):
    def test_predictions(self):
        widths = (15, 15, 39, 51, 99, 132)
        codes = (4, 4, 7, 10, 18, 28)
        for i, name in enumerate(FAMILIES):
            p = permutation(name)
            for order in ("left", "right"):
                r, _ = exact_summary(p, name, order)
                self.assertEqual(r["rank"], 15 if order == "left" else widths[i])
                self.assertEqual(
                    r["sufficient_class_width"], 4 if order == "left" else codes[i]
                )
                self.assertEqual(r["associative"], 1 if i == 0 else 1 / 16)
                self.assertAlmostEqual(r["min_class_margin"], 0.125)

    def test_fresh_permutations(self):
        # Deterministic property test of the proof, no network training.
        rng = np.random.default_rng(81)
        for _ in range(20):
            p = rng.permutation(8)
            for order in ("left", "right"):
                exact_summary(p, "random", order)
                weights = factors(p, order, H=7)
                self.assertTrue(np.array_equal(cube(weights), polynomial(weights)))

    def test_tied_binary_layer_witness(self):
        from experiments.algebra import characters

        h = characters(16)[:, 1:]
        for name, order in product(FAMILIES, ("left", "right")):
            p = permutation(name)
            d = h / 16
            w = (h, h[p], d) if order == "left" else (h[p], h, d)
            pred, _ = MODELS["treeL" if order == "left" else "treeR"].forward(np.stack(w))
            np.testing.assert_array_equal(pred, target(labels(table(p), order), 16))

    def test_mixed_bounds(self):
        m = spectrum(permutation("mixed"), "right")
        self.assertAlmostEqual(best_error(m, 64), 17 / 60)
        self.assertAlmostEqual(best_error(m, 16), 11 / 15)

    def test_finite_differences(self):
        rng = np.random.default_rng(18)
        for name, model in MODELS.items():
            w = rng.normal(0, 0.25, (model.n, 5, 7))
            out, back = model.forward(w)
            probe = rng.normal(size=out.shape)
            grad = back(probe)
            for _ in range(3):
                v = rng.standard_normal(w.shape)
                eps = 1e-6
                difference = model.forward(w + eps * v)[0] - model.forward(w - eps * v)[0]
                finite = np.sum(difference * probe) / (2 * eps)
                np.testing.assert_allclose(
                    finite, np.sum(grad * v), rtol=1e-7, atol=1e-7, err_msg=name
                )

    def test_linear_relabeling(self):
        # At full coverage, relabeling two lookup tables conjugates whole updates.
        p = permutation("linear")
        base = TableConfig("identity", "left", "product", 20, 41, 1.0, 6, dtype="float64")
        for order in ("left", "right"):
            cfg = replace(base, task="linear", order=order)
            init = initialize(cfg, 16)
            slots = [np.arange(16), p, p if order == "left" else p[p], np.arange(16)]

            def changed(w):
                return np.stack([t[r] for t, r in zip(w, slots)])

            r1, _, w1 = train(base, initial=init, keep_weights=True)
            r2, _, w2 = train(cfg, initial=changed(init), keep_weights=True)
            np.testing.assert_allclose(changed(w1), w2, atol=1e-11)
            self.assertAlmostEqual(r1["train_error"], r2["train_error"], places=11)

    def test_no_heldout_gradient(self):
        rng = np.random.default_rng(18)
        for name in MODELS:
            cfg = TableConfig("identity", "left", name, 7, 91, 0.5, 3)
            m = train_mask(cfg, 5)
            v = rng.integers(0, 5, m.shape)
            _, _, w = train(cfg, values=v, keep_weights=True)
            v[~m] = (v[~m] + 1) % 5
            _, _, w2 = train(cfg, values=v, keep_weights=True)
            np.testing.assert_array_equal(w, w2)
