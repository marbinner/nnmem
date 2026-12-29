"""Algebra and update checks for the ReLU separation in study 10c."""

from itertools import product
from shutil import which
import unittest
import numpy as np
from experiments.relu_bounds import (
    bounds,
    initial_size,
    initialize,
    inputs,
    target,
    representatives,
    spline,
    forward,
    step,
    executable,
    fit,
)


class ReluBounds(unittest.TestCase):
    def test_every_missing_feature_pattern_up_to_reordering(self):
        for k in range(1, 6):
            words = np.array(list(product(range(4), repeat=k)))
            for bare in range(k + 1):
                x = inputs(words, bare)
                mass = 0.0
                y = np.zeros(len(words), complex)
                for sel in product((0, 1), repeat=bare):
                    w, v = spline(k, bare, sel)
                    y += forward(x, w, v)
                    mass += abs(v) @ abs(w).sum(1)
                np.testing.assert_allclose(y, target(words), atol=1e-12, rtol=0)
                self.assertLessEqual(mass, (1 + 18 * k * k) * 2 ** (bare / 2))
                self.assertGreaterEqual(mass, 2 ** (bare / 2))

    def test_spline_weights(self):
        for k in (1, 2, 4, 7, 13, 32, 128):
            words = representatives(k)
            m = 3 * k + 1
            w, v = initialize(k)
            self.assertEqual(words.shape, (m, k))
            np.testing.assert_array_equal(words.sum(1), np.arange(m))
            np.testing.assert_allclose(np.sum(w**2), initial_size(k), rtol=1e-13)
            np.testing.assert_allclose(np.sum(abs(v) ** 2), 1 / (16 * m), rtol=1e-13)
            np.testing.assert_allclose(
                forward(inputs(words, 0), w, v), target(words), atol=1e-8, rtol=0
            )
        self.assertGreater(bounds(128)["bare_fixed_population_lower"], 4e34)
        self.assertLess(bounds(128)["enriched_steps_upper"], 6e17)

    def test_gate_and_size_bounds(self):
        rng = np.random.default_rng(1031)
        for k in (2, 3, 5):
            words = np.array(list(product(range(4), repeat=k)))
            y = target(words)
            m = 3 * k + 1
            w = rng.normal(size=(12, m))
            v = rng.normal(size=12) + 1j * rng.normal(size=12)
            for bare in range(k + 1):
                x = inputs(words, bare)
                g = x @ w.T
                h = g.clip(min=0)
                corr = abs(y @ h) / len(y)
                self.assertTrue((corr <= abs(w).sum(1) * 2 ** (-bare / 2) + 1e-11).all())
                gated = (g > 0) * y[:, None]
                self.assertLessEqual(
                    abs(gated.T @ x).max() / len(y), (bare + 1) * 2 ** (-bare / 2) + 1e-11
                )
                size = np.sum(w**2) + np.sum(abs(v) ** 2)
                eta = 1 / (8 * m * size)
                a, b = step(x, y, w, v, eta)
                self.assertLessEqual(np.sum(a**2) + np.sum(abs(b) ** 2), size + 2 * eta)

    @unittest.skipUnless(which("c++"), "C++ compiler needed for the fast update")
    def test_native_training_matches_matrix_gradient(self):
        with executable() as path:
            for k in (2, 3):
                words = representatives(k)
                y = target(words)
                s = initial_size(k)
                for bare in (0, k):
                    x = inputs(words, bare)
                    for adaptive in (False, True):
                        w, ref = initialize(k)
                        v = ref * 0
                        for _ in range(11):
                            size = (np.sum(w**2) + np.sum(abs(v) ** 2)) if adaptive else s
                            eta = 1 / (8 * len(w) * max(s, size))
                            w, v = step(x, y, w, v, eta)
                        wc, vc, info = fit(path, k, bare, adaptive, 11, False)
                        self.assertEqual(info["steps"], 11)
                        np.testing.assert_allclose(w, wc, atol=1e-11, rtol=0)
                        np.testing.assert_allclose(v, vc, atol=1e-14, rtol=0)
