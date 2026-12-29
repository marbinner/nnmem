"""Small numerical checks, independent of the saved results."""
import unittest
import pilot as p
import numpy as np
from check_pairs import labelings
from omission import fit


class PilotTests(unittest.TestCase):
    def test_geometry(self):
        for _, labels, rho, x, y, _ in p.paired(3):
            expected = np.kron([[1., rho], [rho, 1.]], np.eye(32))
            np.testing.assert_allclose(x @ x.T, expected, atol=1e-12)
            np.testing.assert_array_equal(y[:32], y[32:] * (1 if labels == 'agree' else -1))
            self.assertEqual(y.sum(), 0.)

    def test_labels(self):
        *_, x, _, _ = next(p.digits(20, *p.load_digits(return_X_y=True)))
        variants = list(labelings(x, 20))
        self.assertGreater(variants[2][2], variants[0][2])
        for _, _, _, y in variants:
            self.assertEqual(y.sum(), 0.)
            np.testing.assert_array_equal(y[:64], variants[0][3][:64])

    def test_gradient_and_kernel(self):
        x = p.unit(np.random.default_rng(0).normal(size=(8, 4)))
        y = np.tile([1., -1.], 4)
        w, a = p.init(2, 4, 64)
        scale = 1 / np.sqrt(len(a))
        params = np.r_[w.ravel(), a]
        def forward(theta):
            h = np.maximum(x @ theta[:w.size].reshape(w.shape), 0.)
            return h @ theta[w.size:] * scale
        eps = 1e-6
        jac = np.stack([(forward(params + d) - forward(params - d)) / (2 * eps)
                        for d in eps * np.eye(len(params))], axis=1)
        res = forward(params) - y
        pred = p.linearized_steps(x, y, w, a)
        p.gd_step(x, np.maximum(x @ w, 0.), res, w, a, scale)
        np.testing.assert_allclose(np.r_[w.ravel(), a], params - p.LR * jac.T @ res, atol=1e-9)
        for step in range(p.MAX_STEPS + 1):
            if np.mean(res**2) <= p.TARGET:
                break
            res -= p.LR * jac @ (jac.T @ res)
        self.assertEqual(pred, step)

    def test_omission_ignores_label(self):
        _, _, _, x, y, _ = next(p.paired(2))
        before = fit(7, x, y, 3)
        y[3] *= -1
        np.testing.assert_array_equal(fit(7, x, y, 3), before)


if __name__ == '__main__':
    unittest.main()
