"""Direct checks for the paired multiplicative tasks."""
import unittest
import numpy as np
from experiments.product import (tasks, match, value_jac, step, direct_gd,
                                 predictions, full_flow, row_time, uneven, ETA)


class Products(unittest.TestCase):
    def test_matches_and_first_step(self):
        e=.08
        for dense in (True,False):
            a,b,y,w=tasks(e,3,50,dense)
            self.assertLess(max(match(a,b,y,w).values()),2.e-14)
            self.assertGreater(np.linalg.norm(a-b),1.)
            f,J=value_jac(a,w)
            np.testing.assert_allclose(J @ J.T,np.eye(24)*e**4,atol=1e-15)
            f1,_=value_jac(a,step(w,a,y,ETA))
            np.testing.assert_allclose(f1,ETA*e**4*y,atol=1e-16)

    def test_kernel_is_not_constant(self):
        e=.125
        a,b,y,w=tasks(e,1,123,True)
        d=[]
        for x in (a,b):
            _,J=value_jac(x,step(w,x,y,ETA))
            d.append(np.diag(J @ J.T))
        self.assertGreater(np.max(abs(d[0]-d[1])),1e-7)
        self.assertAlmostEqual(d[0].mean(),d[1].mean(),places=13)

    def test_direct_and_row_times(self):
        a,b,y,w=tasks(.125,1,321,True)
        ref=predictions(3)
        for task,label in ((a,'A'),(b,'B')):
            end,mean=full_flow(w,task,y,500)
            self.assertAlmostEqual(end,ref['time_'+label],places=8)
            self.assertAlmostEqual(mean,ref['mean_'+label],places=8)

    def test_independent_row_labels(self):
        a,b,y,w=tasks(.125,1,321,True)
        signs=np.random.default_rng(259).choice([-1.,1.],8)
        for x in (a,b):
            self.assertEqual(direct_gd(w,x,y,1000), direct_gd(w,x,signs,1000))

    def test_order(self):
        e=.05
        d=uneven(e)
        self.assertGreater(row_time(e,e),row_time(d,e*e/d))
        self.assertGreater(row_time(d,e*e/d),row_time(1.,e*e))
