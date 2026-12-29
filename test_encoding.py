"""Independent enumeration and coefficient checks for the cyclic width bounds."""

from itertools import combinations, product
from math import comb, factorial
import unittest

import numpy as np

from experiments.encoding import enc4, weights, upper, lower, confirm
from experiments.panels import read_panel


class EncodingTests(unittest.TestCase):
    def test_independent_solvers(self):
        for k in range(1, 7):
            self.assertEqual(weights(4, k, False), weights(4, k, True))
        for q, k in [(3, 3), (4, 4), (6, 3)]:
            self.assertEqual(confirm(q, k)["units"], upper(q, k))

    def test_wordwise_forward(self):
        # Use the three raw signs, without the histogram evaluator or kernel.
        enc = np.array([enc4(g) for g in range(4)], dtype=object)
        for k in (1, 2, 3, 4):
            hs, den, w = weights(4, k)
            answers = np.zeros((4**k, 4), dtype=object)
            words = np.array(list(product(range(4), repeat=k)))
            x = enc[words]
            for h, row in zip(hs, w):
                tail = x[:, 1:].sum(1) @ (enc.T @ np.array(h))
                for a in range(4):
                    values = (x[:, 0] @ enc[a] + tail) ** k
                    answers += values[:, None] * np.array(
                        [row[(a - y) % 4] for y in range(4)], dtype=object
                    )
            targets = 4 * (words.sum(1)[:, None] % 4 == np.arange(4)) - 1
            np.testing.assert_array_equal(answers, den * targets.astype(object))

    def test_flattenings(self):
        rng = np.random.default_rng(1000)
        # In each slot try either orthogonal pair of second-harmonic probes.
        for q, k in [(4, 4), (5, 3), (6, 3), (7, 3)]:
            g = np.array(list(product(range(q), repeat=k)))
            theta = 2 * np.pi * g / q
            target = np.exp(1j * theta.sum(1))
            a, b = rng.normal(size=(2, k))
            patterns = set()
            for phi in ([np.pi / 4] * k,) if q == 4 else product([0, np.pi / 4], repeat=k):
                u, v = np.sqrt(2) * np.array([np.cos(theta + phi), np.sin(theta + phi)])
                h = 1 if q == 4 else 0.5
                z = 0.34 + u @ a + v @ b
                values = z**k + 4 * z ** (k - 1) - z
                for r in range(k + 1):
                    rows = list(combinations(range(k), r))
                    cols = list(combinations(range(k), k - r))
                    signal = np.zeros((len(rows), len(cols)), dtype=complex)
                    neuron = np.zeros_like(signal)
                    for i, sub_u in enumerate(rows):
                        for j, sub_v in enumerate(cols):
                            patterns.add((sub_u, sub_v))
                            test = (
                                u[:, sub_u].prod(1)
                                * v[:, sub_v].prod(1)
                                / h ** len(set(sub_u) & set(sub_v))
                            )
                            signal[i, j] = np.mean(test * target)
                            neuron[i, j] = np.mean(test * values)
                            exact = (
                                factorial(k)
                                * np.prod(a[list(sub_u)])
                                * np.prod(b[list(sub_v)])
                            )
                            self.assertAlmostEqual(neuron[i, j].real, exact, places=9)
                    np.testing.assert_allclose(
                        2**k * signal @ signal.conj().T, np.eye(len(rows)), atol=1e-12
                    )
            self.assertEqual(len(patterns), comb(2 * k, k))

    def test_local_probe_average(self):
        for q in range(5, 10):
            theta = 2 * np.pi * np.arange(q) / q
            p = np.zeros((q, q))
            for phi in (0, np.pi / 4):
                u, v = np.sqrt(2) * np.array([np.cos(theta + phi), np.sin(theta + phi)])
                probes = np.array([np.ones(q), u, v, 2 * u * v])
                p += probes.T @ probes / (2 * q)
            np.testing.assert_allclose(p @ p, p, atol=1e-12)
            self.assertAlmostEqual(np.trace(p), 5)

    def test_certificate_values(self):
        self.assertEqual(upper(4, 32), 23936)
        self.assertEqual(comb(32, 16), 601080390)
        self.assertGreater(float(lower(32, upper(4, 32))), 0.99985)
        for row in read_panel("encoding_width.csv"):
            k = int(row["k"])
            ratio = lower(k, upper(4, k))
            self.assertEqual(int(row["error_lower_numerator"]), ratio.numerator)
            self.assertEqual(int(row["error_lower_denominator"]), ratio.denominator)


class MassTests(unittest.TestCase):
    def test_extremizer(self):
        from experiments.cancellation import enumerate_witness, optimum

        for k in range(2, 6):
            width, error, mass = enumerate_witness(k)
            self.assertEqual(width, 2 ** (2 * k - 1))
            self.assertLess(error, 1e-11)
            self.assertAlmostEqual(mass, optimum(k))

    def test_single_neuron_inequality(self):
        from experiments.cancellation import optimum

        rng = np.random.default_rng(1010)
        for k in range(2, 7):
            words = np.array(list(product(range(4), repeat=k)))
            data = np.array([enc4(g) for g in range(4)])[words].reshape(len(words), -1)
            y = 1j ** (words.sum(1) % 4)
            weights = rng.normal(size=(3 * k, 24))
            values = (data @ weights + rng.normal(size=24)) ** k
            rho = np.hypot(weights[::3], weights[1::3])
            signal = np.abs(y @ values) / len(y)
            np.testing.assert_allclose(
                signal, factorial(k) * rho.prod(0) / 2 ** (k / 2), atol=1e-8
            )
            self.assertTrue(np.all(abs(values).mean(0) > signal * optimum(k)))
