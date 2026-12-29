"""Independent exact checks for composition with a hidden sign table."""

from itertools import product
import unittest
from math import exp

import numpy as np
from scipy.sparse.csgraph import shortest_path

from experiments.composition import (
    OPERATIONS,
    components,
    connected_queries,
    endpoints,
    exact_small,
    observed,
    operation,
    prediction,
    signed_incidence,
    train_check,
)


class SignComposition(unittest.TestCase):
    def test_posteriors_and_derivatives(self):
        rows = list(exact_small())
        self.assertEqual(len(rows), 12)
        self.assertLess(
            max(abs(r["posterior_accuracy"] - r["from_derivative"]) for r in rows), 1e-12
        )
        for name, c in product(("cyclic", "constant"), (0.1, 0.3, 0.7, 1.0, 1.5, 3.0)):
            eps = 1.0e-6
            d = (prediction(name, c + eps)[0] - prediction(name, c - eps)[0]) / (2 * eps)
            self.assertAlmostEqual(prediction(name, c)[1], 1 - d / 2, 8)
        h, a = prediction("cyclic", 1)
        survival = np.sqrt(2 * a - 1)
        self.assertAlmostEqual(survival, 1 - exp(-2 * survival))
        self.assertAlmostEqual(h, survival + (1 - survival) ** 2)

    def test_operation_graph(self):
        for m, name in product((4, 8), OPERATIONS):
            op = operation(m, name)
            u, v = endpoints(op)
            if name != "constant":
                self.assertTrue(np.all(np.bincount(v) == m))
            i, j, k = np.indices((m, m, m))
            np.testing.assert_array_equal(u, (i * m + j).ravel())
            np.testing.assert_array_equal(v, (op[i, j] * m + k).ravel())
            chosen = observed(m, 0.9, 729)
            _, cc = components(op, chosen)
            self.assertEqual(connected_queries(op, cc), np.sum(cc[u] == cc[v]))
            if name == "left":
                self.assertLessEqual(np.bincount(cc).max(), m)

    def test_degree_is_distance(self):
        # Express every degree <= d monomial by the parity vector of its hidden signs.
        for name in ("cyclic", "left", "constant"):
            op = operation(2, name)
            u, v = endpoints(op)
            idx = np.arange(len(u))
            labels = (1 << u) ^ (1 << v)
            for chosen in product((False, True), repeat=len(u)):
                active = idx[np.array(chosen)]
                graph = np.zeros((4, 4))
                graph[u[active], v[active]] = 1
                dist = shortest_path(graph, directed=False, unweighted=True)
                products = {0}
                for degree in range(4):
                    np.testing.assert_array_equal(
                        [int(k) in products for k in labels], dist[u, v] <= degree
                    )
                    products |= {k ^ a for a in products for k in labels[active]}

    def test_gauge_transformation(self):
        op = operation(8, "dihedral")
        u, v = endpoints(op, observed(8, 1, 123))
        signs = np.random.default_rng(83).choice([-1.0, 1.0], 64)
        D = signed_incidence(64, u, v, signs[u] * signs[v]).toarray()
        D0 = signed_incidence(64, u, v, np.ones_like(u)).toarray()
        np.testing.assert_array_equal((D.T @ D) * np.outer(signs, signs), D0.T @ D0)
        rows = list(train_check(8, 1, 321, "cyclic", starts=96))
        expected = rows[-1]["pred_test"]
        self.assertLess(abs(rows[-1]["mean_test"] - expected), 0.04)
        self.assertLessEqual(expected, rows[-1]["optimal_test"] + 1e-10)

    def test_parallel_edges_and_loops(self):
        edges = signed_incidence(
            2, np.array([0, 1, 0]), np.array([1, 0, 0]), np.array([-1, -1, 1])
        )
        np.testing.assert_array_equal(edges.toarray(), [[1, 1], [1, 1], [0, 0]])
