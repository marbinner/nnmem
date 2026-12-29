"""Small exhaustive compatibility, group averaging and Gaussian kernel checks."""

import unittest
from itertools import product
from math import gcd, lcm, prod
import numpy as np

from experiments.composition import operation
from experiments.phase_groups import (
    basis,
    characters,
    orbits,
    survivors,
    minimum,
    groups,
    powers,
    check_group,
)
from experiments.phase_response import independent, shared
from experiments.encoding import enc4
from experiments.panels import read_panel


class PhaseGroups(unittest.TestCase):
    def test_equal_counts(self):
        np.testing.assert_array_equal(powers(4), [(1, 0), (0, 1), (-1, 0), (0, -1)])
        for q in (2, 3, 4, 5, 6, 8, 9, 10, 12, 16):
            for d, _, r in orbits((q,)):
                self.assertEqual(len(r), sum(gcd(d, i) == 1 for i in range(d)))
                mat = [(1,) * q, *r]
                for v in basis(mat):
                    self.assertFalse((np.array(mat) @ v).any())
            selected = [o for o in orbits((q,)) if o[0] == q]
            accepted, _ = survivors((q,), selected)
            prime = all(q % d for d in range(2, q))
            self.assertEqual(1 in accepted, prime)

    def test_prime_power_criterion(self):
        for q in (4, 6, 8, 9, 10, 12, 16, 18, 20, 24, 30):
            opts = list(orbits((q,)))
            for mask in range(1 << len(opts)):
                chosen = [o for i, o in enumerate(opts) if mask >> i & 1]
                orders = [o[0] for o in chosen]
                count = 1
                for p in (2, 3, 5, 7):
                    d = p
                    while d <= q:
                        if d in orders:
                            count *= p
                        d *= p
                survived, _ = survivors((q,), chosen)
                self.assertEqual(set(survived), {i for i in range(q) if (i * count) % q == 0})

    def test_brute_force_multisets(self):
        for group, k in [((4,), 3), ((6,), 3), ((4, 2), 3)]:
            q = prod(group)
            m, chars = characters(group)
            self.assertEqual(m, lcm(*group))
            words = np.array(list(product(range(q), repeat=k)))
            choices = list(orbits(group))
            labels = np.asarray(chars)[:, words].sum(-1) % m
            for mask in range(1 << len(choices)):
                sel = [o for i, o in enumerate(choices) if mask >> i & 1]
                rows = np.array([(1,) * q] + [r for _, _, rs in sel for r in rs])
                loc = rows[:, words].sum(-1).T
                _, idx, inv = np.unique(loc, axis=0, return_index=True, return_inverse=True)
                ok = np.all(labels == labels[:, idx][:, inv.reshape(-1)], axis=1)
                good, _ = survivors(group, sel)
                # Short words can have fewer collisions than arbitrary lengths.
                self.assertTrue(ok[good].all())
                if group != (4, 2):
                    self.assertEqual(np.flatnonzero(ok).tolist(), good)

    def test_group_panel(self):
        rows = read_panel("phase_groups.csv")
        self.assertEqual(len(rows), 39)
        self.assertEqual(sum(int(r["subsets"]) for r in rows), 66980)
        for g, r in zip(groups(), rows, strict=True):
            self.assertEqual(int(r["min_real_width"]), minimum(g))
            if int(r["subsets"]) <= 64:
                self.assertEqual({k: str(v) for k, v in check_group(g).items()}, r)


class PhaseMatrices(unittest.TestCase):
    def test_noncommuting_average(self):
        # A two-dimensional irreducible representation of the six-element
        # dihedral group. Enumerate all words and all path translations.
        q = 6
        op = operation(q, "dihedral")
        inv = np.argmin(op, axis=1)
        pi = []
        for i in range(q):
            c = np.exp(2j * np.pi * i / 3)
            rot = np.diag([c, c.conjugate()])
            pi.append(rot[:, ::-1] if i >= 3 else rot)
        pi = np.array(pi)
        np.testing.assert_allclose(pi[:, None] @ pi[None, :], pi[op], atol=1e-14)
        self.assertGreater(np.linalg.norm(pi[1] @ pi[3] - pi[3] @ pi[1]), 1)
        # Flat coefficients saturate the Cauchy bound.
        phase = np.sqrt(2) * (pi @ np.array([1, 1]) / np.sqrt(2))[:, 0]
        np.testing.assert_allclose(abs(phase), 1)
        mat = np.mean(pi * phase.conj()[:, None, None], axis=0)
        self.assertAlmostEqual(np.linalg.norm(mat, 2), 1 / np.sqrt(2))
        rng = np.random.default_rng(116)
        for k in (2, 3):
            words = np.array(list(product(range(q), repeat=k)))
            e = words[:, 0]
            for j in range(1, k):
                e = op[e, words[:, j]]
            target = pi[e]
            w = rng.normal(size=(k, q))
            h = np.maximum(0, w[np.arange(k), words].sum(1)).reshape((q,) * k)
            m = np.mean(target * h.ravel()[:, None, None], axis=0)
            self.assertGreater(np.linalg.norm(m), 1e-6)
            out = np.zeros_like(target)
            for a in product(range(q), repeat=k + 1):
                loc = tuple(op[op[inv[a[j]], words[:, j]], a[j + 1]] for j in range(k))
                coeff = pi[a[0]] @ m @ pi[a[-1]].conj().T
                out += h[loc][:, None, None] * coeff
            scale = np.linalg.norm(m) ** 2 / 2
            np.testing.assert_allclose(out / (q ** (k + 1) * scale), target, atol=1e-10)

    def test_direct_gaussian(self):
        # Compute the full word-by-word arc-cosine kernel including the
        # affine part. Neither word counts nor signed histograms enter.
        for k in range(2, 5):
            words = np.array(list(product(range(4), repeat=k)))
            y = 1j ** (words.sum(1) % 4)
            for extra in (True, False):
                coords = np.asarray([enc4(i) for i in range(4)])[:, : 2 + int(extra)] / 2
                for rule in ("iid", "shared", "alternating"):
                    if rule == "iid":
                        x = coords[words].reshape(len(y), -1)
                        formula = independent(k, extra)
                    else:
                        slot = np.ones(k, int)
                        if rule == "alternating":
                            slot[1::2] = -1
                        x = (coords[(words * slot) % 4] * slot[:, None]).sum(1)
                        formula = shared(k, extra, rule == "alternating")[0]
                    dot = x @ x.T + k * k
                    length = np.sqrt(np.diag(dot))
                    pair = np.outer(length, length)
                    theta = np.arccos(np.clip(dot / pair, -1, 1))
                    kernel = (np.sin(theta) * pair + dot * (np.pi - theta)) / (2 * np.pi)
                    exact = np.vdot(y, kernel @ y) / len(y) ** 2
                    self.assertAlmostEqual(exact.real, formula, places=12)
                    self.assertAlmostEqual(exact.imag, 0, places=13)

    def test_certified_ratios(self):
        rows = {
            int(r["k"]): r
            for r in read_panel("phase_response.csv")
            if r["encoding"] == "three"
        }
        for r in read_panel("phase_certificates.csv"):
            t = rows[int(r["k"])]
            for prefix, key in (
                ("ratio", "squared_gradient_ratio"),
                ("iid", "iid"),
                ("shared", "shared"),
            ):
                factor = 10.0 ** int(r[prefix + "_exponent"])
                lo, hi = [int(r[prefix + "_" + tag]) * factor for tag in ("lo", "hi")]
                self.assertTrue(lo < float(t[key]) < hi)
