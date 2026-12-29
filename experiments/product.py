"""Study 05. Same model, same augmented moments and initial kernel, rotated inputs."""
from itertools import product
from math import asinh, log, pi, sinh, sqrt

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from .shrinking import H, save

ETA = .05
J_FLOW = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24)
J_GD = J_FLOW[:6]
SEEDS = range(5500, 5504)


def uneven(e):
    """Largest of the two initial factors for B."""
    s = (1+e**2)**2/2
    return sqrt((s + sqrt(s*s - 4*e**4))/2)


def blocks(e):
    d = uneven(e)
    a = np.array([(e,e), (e,e), (1.,e*e), (e*e,1.)])
    b = np.array([(d,e*e/d), (e*e/d,d)]*2)
    return tuple(np.stack((z,-z), axis=1).reshape(8,2) for z in (a,b))


def rotate(a,b):
    """Two Householder reflections on zero-sum columns. Both fix the ones vector."""
    O = np.eye(len(a))
    for x,y in zip(a.T,b.T):
        diff = O @ x-y
        norm = np.linalg.norm(diff)
        if norm>1e-14:
            v = diff/norm
            O -= np.outer(2*v,v @ O)
    return O


def tasks(e, nblocks, seed, dense):
    a,b = blocks(e)
    O = rotate(a,b)
    n = 8*nblocks
    rng = np.random.default_rng(seed)
    bits = rng.choice([-1.,1.], nblocks)
    signs = np.tile([1.,-1.], n//2)
    y = signs*np.repeat(bits,8)
    A = np.diag(signs)
    B = A @ np.kron(np.eye(nblocks),O)
    W = np.column_stack([np.zeros(n), np.tile(a,(nblocks,1))])
    if dense:
        q,_ = np.linalg.qr(rng.standard_normal((n,n)))
        A,B,W = A @ q, B @ q, q.T @ W
    return A,B,y,W


def value_jac(x,W):
    a,b,c = (x @ W).T
    J = np.hstack([col[:,None]*x for col in (b*c,a*c,a*b)])
    return a*b*c, J


def match(A,B,y,W,eta=ETA):
    """Report maximum entrywise absolute errors on every matched quantity."""
    def diagnostics(x):
        f,jac = value_jac(x,W)
        cols = np.column_stack([x,y])
        g = (jac.T @ (f-y)).reshape(3,-1).T
        f1,_ = value_jac(x,W-eta*g)
        return dict(row=x @ x.T, col=cols.T @ cols, output=f, kernel=jac @ jac.T,
                    gradient=g, first=f1)
    a,b = diagnostics(A),diagnostics(B)
    return {'diff_'+k:np.max(abs(a[k]-b[k])) for k in a}


def step(W, x, y, eta):
    a,b,c = (x @ W).T
    err = a*b*c-y
    return W-eta*(x.T @ np.stack((err*b*c,err*a*c,err*a*b),axis=1))


def direct_gd(W, x, y, cap, eta=ETA):
    """All parameters train. No row-wise decomposition used here."""
    mean = -1
    for count in range(cap+1):
        a,b,c = (x @ W).T
        err = a*b*c-y
        sq = err*err
        if mean<0 and sq.mean()<=.05:
            mean=count
        if sq.max()<=.05:
            return count,mean
        if count<cap:
            W = W-eta*(x.T @ np.stack((err*b*c,err*a*c,err*a*b),axis=1))
    return -1,mean


def full_flow(W, x, y, cap):
    def rhs(t,w):
        pred,J = value_jac(x,w.reshape(3,-1).T)
        return J.T @ (y-pred)

    def worst(t,w):
        err = (x @ w.reshape(3,-1).T).prod(axis=1)-y
        return np.max(err*err)-.05

    def mean(t,w):
        err = (x @ w.reshape(3,-1).T).prod(axis=1)-y
        return np.mean(err*err)-.05

    worst.terminal=True
    worst.direction=mean.direction=-1
    sol = solve_ivp(rhs,(0.,cap),W.T.flatten(),rtol=1e-11,atol=1e-14,
                    method='DOP853',events=(worst,mean))
    if not all(len(t)==1 for t in sol.t_events):
        raise ArithmeticError('unresolved crossing')
    return [t[0] for t in sol.t_events]


def row_time(b,c,h=H):
    """Time to fit one row from (0,b,c), using a = c sinh(v) in the integral."""
    if c>b:
        b,c = c,b

    def pred(a):
        return a*sqrt((a*a+b*b)*(a*a+c*c))

    target = brentq(lambda a: pred(a)-h,0.,1.,xtol=1e-15)

    def integrand(v):
        a = c*sinh(v)
        return 1/((1-pred(a))*sqrt(a*a+b*b))

    return quad(integrand,0.,asinh(target/c),epsabs=1e-11,epsrel=1e-12)[0]


def mean_time(e):
    """A has equal fractions of two row types. B has one type only."""
    # When the faster residual is negligible, bound the error analytically.
    lower = row_time(e,e,h=1-sqrt(.1))
    dt = lower-row_time(1.,e**2)
    if dt>16.:
        # After reaching H the faster residual contracts at rate >=3*H**(4/3).
        # Its squared value here is below 1e-30.
        return lower

    def rhs(t,v):
        a,b,c = v.reshape(3,2)
        err = 1-a*b*c
        return np.concatenate([err*b*c,err*a*c,err*a*b])

    def done(t,v):
        return np.mean((1-v.reshape(3,2).prod(axis=0))**2)-.05

    done.terminal=True
    res=solve_ivp(rhs,(0.,100/e),np.array([0.,0.,e,1.,e,e*e]),method='DOP853',
                  rtol=1e-11,atol=1e-14,events=done)
    return res.t_events[0][0]


def predictions(j):
    e=2.**-j
    d=uneven(e)
    tA,tB = row_time(e,e),row_time(d,e*e/d)
    return dict(j=j, e=e, time_A=tA, time_B=tB, ratio=tA/tB,
                mean_A=mean_time(e), mean_B=tB, scaled_A=e*tA, scaled_B=tB/log(1/e),
                predicted_A=pi/2, predicted_B=2*sqrt(2), frozen_time=-log(1-H)/e**4)


def run(j,nblocks,seed,dense):
    e=2.**-j
    A,B,y,W=tasks(e,nblocks,seed,dense)
    cap=int(100/e)
    r=dict(j=j, blocks=nblocks, seed=seed, dense=int(dense), rate=ETA, cap=cap,
           **match(A,B,y,W))
    for label,x in zip('AB',(A,B)):
        steps,mean=direct_gd(W,x,y,cap)
        r['steps_'+label]=steps
        r['mean_'+label]=mean
        direct = full_flow(W,x,y,cap) if j<=6 else ('','')
        r['direct_'+label], r['direct_mean_'+label]=direct
    return r


if __name__=='__main__':
    flow = [predictions(j) for j in J_FLOW]
    save(flow,'product_flow.csv')
    data = [run(*args) for args in product(J_GD,(1,4),SEEDS,(False,True))]
    save(data,'product_gd.csv')
    print('Timeouts',sum(r[k]<0 for r in data for k in ('steps_A','steps_B')))
