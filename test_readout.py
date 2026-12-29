"""Checks for the frozen-feature interventions on algebraic tasks."""

import unittest

import numpy as np

from experiments.algebra import factors, permutation
from experiments.rare import design, alternatives, LAMBDA
from experiments.simple_rule import task, intervention


class Readout(unittest.TestCase):
    def test_product_gram_and_scale(self):
        rng = np.random.default_rng(137)
        w = rng.standard_normal((4, 6, 9))
        mask = rng.random((6, 6, 6)) < 0.45
        y = rng.integers(6, size=mask.sum())
        f, d, gram = design(w)
        np.testing.assert_allclose(gram, f.T @ f, atol=1e-10)
        a, diag = alternatives(w, mask, y)
        scale = rng.uniform(0.2, 4.0, 9)
        w[0] *= scale
        w[3] /= scale
        b, diag2 = alternatives(w, mask, y)
        for k in a:
            if k != "ordinary":
                np.testing.assert_allclose(a[k], b[k], atol=1e-10, err_msg=k)
        self.assertAlmostEqual(diag["visibility_min"], diag2["visibility_min"])
        np.testing.assert_array_equal(a["clip"].argmax(-1), a["original"].argmax(-1))

    def test_joint_refit_and_bound(self):
        rng = np.random.default_rng(87)
        mask = rng.random((5, 5, 5)) < 0.25
        y = rng.integers(5, size=mask.sum())
        for width in (7, 100):
            w = rng.standard_normal((4, 5, width))
            scores, _ = alternatives(w, mask, y)
            f, _, _ = design(w)
            ref = np.eye(5)[y] - 0.2
            A = np.vstack([f[mask.ravel()], np.sqrt(LAMBDA) * f[~mask.ravel()]])
            B = np.zeros((125, 5))
            B[: len(y)] = ref
            coef = np.linalg.lstsq(A, B, rcond=None)[0]
            np.testing.assert_allclose(scores["joint"], f @ coef, atol=1e-9)
            self.assertLessEqual(
                np.linalg.norm(scores["joint"][~mask.ravel()]),
                np.linalg.norm(ref) / (2 * np.sqrt(LAMBDA)) + 1e-10,
            )

    def test_coherent_and_uniform_features(self):
        mask = np.zeros(4096, bool)
        mask[:1024] = True
        w = np.stack(factors(permutation("mixed"), "right", 64))
        _, diag = alternatives(w, mask, np.zeros(mask.sum(), int))
        self.assertEqual(diag["visibility_min"], 0.25)
        self.assertEqual(diag["low"], 0)
        w[0, :, 0] = 0
        w[0, -1, 0] = 1
        _, diag = alternatives(w, mask, np.zeros(mask.sum(), int))
        self.assertEqual(diag["visibility_min"], 0)
        self.assertEqual(diag["low"], 1)

    def test_rare_labels(self):
        original, simpler = task()
        self.assertEqual(np.mean(original == simpler), 13 / 16)
        mask = np.random.default_rng(4).random(original.shape) < 0.25
        for name in ["unchanged", "replace", "move", "shuffle"]:
            y = intervention(name, mask, 19)
            np.testing.assert_array_equal(y[~mask], original[~mask])
            if name == "replace":
                np.testing.assert_array_equal(y[mask], simpler[mask])
            else:
                np.testing.assert_array_equal(
                    np.sort((y ^ simpler)[mask]), np.sort((original ^ simpler)[mask])
                )
