"""Verify gradients, grouping, and the independence of post-training decoding."""

from itertools import product
import unittest

import numpy as np

from experiments.algebra import FAMILIES, permutation, table, labels, characters
from experiments.table_fit import Compose
from experiments.word_transfer import (
    anchor_loss,
    binary_scores,
    soft_words,
    recover,
    compose_hard,
    spectral_fit,
)


class Transfer(unittest.TestCase):
    def test_reconstruction(self):
        rng = np.random.default_rng(71)
        for name, reverse in product(FAMILIES, (False, True)):
            op = table(permutation(name))
            perm = rng.permutation(16)
            op = perm[op[perm][:, rng.permutation(16)]]
            t = labels(op, "right" if reverse else "left")
            for x, y in rng.integers(0, 16, (12, 2)):
                decoded, collisions = recover(t, (x, y, op[x, y]), reverse)
                self.assertEqual(collisions, 0)
                np.testing.assert_array_equal(decoded, op)

    def test_soft_and_discrete(self):
        rng = np.random.default_rng(97)
        w = rng.normal(size=(3, 5, 7))
        rows = np.indices((5,) * 3).reshape(3, -1).T
        op = rng.integers(0, 5, (5, 5))
        for reverse in (False, True):
            out = Compose(reverse).forward(w)[0] + 0.2
            np.testing.assert_allclose(
                soft_words(w, rows, reverse).reshape(out.shape), out, atol=1e-10
            )
            scores = binary_scores(w, reverse)
            np.testing.assert_allclose(
                soft_words(w, rows[:, :2], reverse), scores[rows[:, 0], rows[:, 1]]
            )
            true = labels(op, "right" if reverse else "left")
            np.testing.assert_array_equal(compose_hard(op, rows, reverse), true.ravel())

    def test_optional_gradient(self):
        rng = np.random.default_rng(411)
        w = rng.normal(size=(3, 6, 11))
        for reverse in (False, True):
            anchor = (2, 3, 1)
            loss, g = anchor_loss(w, anchor, reverse)
            expected = (binary_scores(w, reverse)[2, 3] - np.eye(6)[1]) ** 2
            self.assertAlmostEqual(loss, 0.05 * expected.sum() / (1 - 1 / 6))
            for direction in rng.standard_normal((5, *w.shape)):
                d = 1e-6 * direction
                diff = (
                    anchor_loss(w + d, anchor, reverse)[0]
                    - anchor_loss(w - d, anchor, reverse)[0]
                )
                self.assertAlmostEqual(diff / 2e-6, np.sum(direction * g), places=6)

    def test_spectral_distances(self):
        q = 16
        phi = characters(q)
        signs = np.r_[1, (-1) ** np.arange(1, q)]
        p = permutation("mixed")
        for n in (0, 3, 9):
            signs[1 : n + 1] = 0
            mat = (phi.T * signs) @ phi / q
            y = mat[table(p)]
            out = spectral_fit(y, p)
            self.assertEqual(out["missing_modes"], n)
            self.assertAlmostEqual(out["distance_signed"], n / 15)
            self.assertAlmostEqual(out["distance_subset"], 0.0)
