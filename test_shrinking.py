"""Numerical checks for study 03."""
import unittest
import numpy as np
from experiments.shrinking import flow, quartet, psi, initial_modes, H, observations
from experiments.validate_shrinking import full_time, predictions


class TanhPairChecks(unittest.TestCase):
    def test_contrast_algebra(self):
        u = np.array([-.35, -.11, .4, .67])
        z = np.array([.5, 0., .6, .2])
        phi, dz, _ = psi(np.sinh(u)**2, z)
        hi, lo = np.tanh(u+z), np.tanh(u-z)
        np.testing.assert_allclose(phi, (hi-lo)/2, atol=1e-15)
        np.testing.assert_allclose(dz, 1-(hi**2+lo**2)/2, atol=1e-15)
        small, _, _ = psi(np.sinh(u)**2, z*1e-20)
        np.testing.assert_allclose(small, z*1e-20/np.cosh(u)**2, rtol=1e-14)

    def test_gradient_and_threshold(self):
        for flip in (False, True):
            p, q = quartet(5, 4)
            b, d = .17, .0625
            x, y = observations(d, flip)
            y0 = np.concatenate((np.zeros_like(p), p, q))
            _, jac = predictions(x, y0, b)
            t, frozen, err, _ = flow(p, q, d, b, flip)
            target = -np.log(1-H)
            np.testing.assert_allclose((jac @ jac.T) @ y/2, target*y/frozen, atol=1e-14)
            self.assertAlmostEqual(err, 1-H, places=9)
            direct = full_time(p, q, d, b, flip, tol=2e-8)
            self.assertLess(abs(direct/t-1), 1e-6)

    def test_no_bias(self):
        p, q = quartet(7, 12)
        a = flow(p, q, .04, 0., False)
        b = flow(p, q, .04, 0., True)
        self.assertEqual(a, b)
        self.assertEqual(flow(p, q, 0., 0., True)[0], np.inf)

    def test_inner_jacobian(self):
        rng = np.random.default_rng(7)
        theta = rng.standard_normal(12)
        x = rng.standard_normal((2, 2))
        h = 1e-5
        _, jac = predictions(x, theta, .1)
        finite = np.array([(predictions(x, theta+v, .1)[0] -
                            predictions(x, theta-v, .1)[0])/(2*h) for v in h*np.eye(12)])
        np.testing.assert_allclose(jac, finite.T, atol=1e-9)

    def test_modes(self):
        for flip in (False, True):
            d, b = .032, .2
            x, y = observations(d, flip)
            p, q = quartet(3004, 8)
            u, z = initial_modes(p, q, d, b, flip)
            features = np.tanh(x @ np.stack((p, q))+b)
            np.testing.assert_allclose(abs(y @ features/2), psi(np.sinh(u)**2, z)[0])


class CrossChecks(unittest.TestCase):
    def test_full_hessian(self):
        from experiments.validate_shrinking import hessian
        rng = np.random.default_rng(7331)
        theta = rng.standard_normal(24)
        x, y = observations(.3, True)

        def grad(t):
            f, jac = predictions(x, t, .3)
            return jac.T @ (f-y)/2

        eps=1e-5
        finite=np.column_stack([(grad(theta+v)-grad(theta-v))/(2*eps)
                                for v in eps*np.eye(24)])
        np.testing.assert_allclose(hessian(x,y,theta,.3),finite,atol=1e-9)

    def test_reconstruction_and_transverse_limit(self):
        from experiments.transverse import local_check
        for C in (0,1,2):
            row = local_check(8,7314,18,C)
            self.assertGreater(row['cosine'], .99999)
            self.assertLess(abs(row['scaled']/row['prediction']-1), 5e-5)
            self.assertAlmostEqual(row['below'], -.5, places=4)
            self.assertAlmostEqual(row['above'], -2, places=4)
