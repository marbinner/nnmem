"""Check the normalization, Bessel expression and the discrete symmetric solver."""

from math import exp, log, sqrt, sinh
import shutil
import unittest

import numpy as np
from scipy.integrate import quad

from experiments.offset import cases, discrete, EXPONENTS, H, measured, predict
from experiments.panels import read_panel


class AdditiveLaw(unittest.TestCase):
    def test_delay_by_integration(self):
        delta = 0.0125
        u = np.array([0.0, 0.3, -0.7, 0.5, 1.0])
        r = np.array([0.0, 0.6, 1.0, 2.0, 40.0])
        total = 0.0
        for a, b in zip(u, r, strict=True):
            if b > 0:
                # Change variables t=r sinh(v).
                integral = quad(lambda t: exp(-2 * t * t) / sqrt(b * b + t * t), 0.0, np.inf)[
                    0
                ]
                total += b * b * exp(-2 * sinh(a) ** 2 * integral)
        expected = log(4 * H * sqrt(len(u)) / ((1 - H) * delta * total))
        self.assertAlmostEqual(expected, predict(u, delta * r, delta)[0], places=12)

    def test_published_values(self):
        for mode, exponents, wins in [
            ("flow", EXPONENTS, (672, 498)),
            ("gd", EXPONENTS[:3], (288, 210)),
        ]:
            rows = read_panel(f"offset_{mode}.csv")
            counts = {"A": 0, "B": 0}
            for row, (spec, _, _) in zip(rows, cases(exponents), strict=True):
                for key, value in measured(spec, float(row["time"])).items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(value, float(row[key]), places=10)
                    else:
                        self.assertEqual(str(value), row[key])
                if mode == "gd":
                    self.assertEqual(float(row["time"]), 0.1 * int(row["steps"]))
                counts[row["problem"]] += abs(float(row["error"])) < abs(
                    float(row["base_error"])
                )
            self.assertEqual(tuple(counts.values()), wins)

    @unittest.skipUnless(shutil.which("c++"), "optional C++17 compiler")
    def test_solver_without_symmetry_compression(self):
        # Fast verification using a larger gap than the full study.
        from unittest.mock import patch

        with (
            patch("experiments.offset.WIDTHS", (8,)),
            patch("experiments.offset.GAMMAS", (1.0,)),
            patch("experiments.offset.SEEDS", (3700,)),
        ):
            check = list(discrete((4,)))
            for row, (_, args, (u, z)) in zip(check, cases((4,)), strict=True):
                delta = args[2]
                a = np.zeros_like(u)
                for i in range(50000):
                    hi = np.tanh(z + u)
                    lo = np.tanh(z - u)
                    phi = (hi + lo) / 2
                    f = a @ phi / sqrt(len(a))
                    if f >= H:
                        break
                    dt = 0.1 * (1 - f) / sqrt(len(a))
                    u = u + (1 - delta**2) * dt * a * (lo**2 - hi**2) / 2
                    z = z + delta**2 * dt * a * (1 - (hi**2 + lo**2) / 2)
                    a = a + dt * phi
                self.assertEqual(i, row["steps"])
