"""Study 03b. Predict local sharpness and challenge the symmetry numerically."""
from itertools import product
from math import ceil, sqrt

import numpy as np

from .shrinking import flow, quartet, observations, save, H
from .validate_shrinking import hessian, predictions
from .discrete import calculate

SEEDS = range(3400, 3408)
EXPONENTS = (7, 9, 11, 15, 19, 23)


def local_check(width, seed, j, C):
    delta = 2.**-j
    flipped = C != 0
    bias = C*sqrt(delta/sqrt(width)) if flipped else delta**.75
    p, q = quartet(seed, width)
    t, theta = flow(p, q, delta, bias, flipped, return_weights=True)
    x, y = observations(delta, flipped)
    y_perp = np.array([1., -y[1]])
    f, jac = predictions(x, theta, bias)
    if np.max(abs(f-y*H)) > 1.e-7:
        raise ArithmeticError('Wrong threshold')
    normal = jac.T @ y_perp/2
    normal /= np.linalg.norm(normal)
    eig, vec = np.linalg.eigh(hessian(x, y, theta, bias))
    cosine = abs(vec[:, -1] @ normal)
    k = C**2
    w = sqrt(H*H+k*k/4)-k/2
    eta_c = 2*delta*sqrt(width)/w
    row = dict(width=width, seed=seed, j=j, C=C, flow_time=t, eta_c=eta_c, curvature=eig[-1],
               scaled=eig[-1]*delta*sqrt(width), prediction=w, cosine=cosine)
    # Perturb the dominant eigenmode. Approximate the derivative of one GD update.
    v = vec[:, -1]
    eps = 1.e-5
    for mult, key in [(.75, 'below'), (1.5, 'above')]:
        def gd(wt):
            f, jac = predictions(x, wt, bias)
            return wt - (mult*eta_c/2)*(jac.T @ (f-y))

        numerical = (gd(theta+eps*v)-gd(theta-eps*v)) @ v/(2*eps)
        row[key] = numerical
        row[key+'_diff'] = numerical - (1-mult*eta_c*eig[-1])
    return row


def challenges(local):
    for r in local:
        if r['width'] != 4 or r['j'] > 11:
            continue
        j, seed, C = r['j'], r['seed'], r['C']
        delta = 2.**-j
        bias = C*sqrt(delta/2) if C else delta**.75
        p, q = quartet(seed, 4)
        for mult, method in product((.75, 1.5), ('tree', 'serial', 'perturbed')):
            eta = mult*r['eta_c']
            cap = ceil(2*r['flow_time']/eta)
            row = dict(j=j, seed=seed, C=C, multiplier=mult, method=method)
            yield row, (delta, bias, p[0], q[0], int(C!=0), int(method!='serial'),
                        1.e-10 if method=='perturbed' else 0., eta, cap)


if __name__ == '__main__':
    local = [local_check(*args) for args in product((4,16), SEEDS, EXPONENTS, (0,1,2))]
    save(local, 'transverse_local.csv')
    print('Maximum derivative check error', max(abs(r[col]) for r in local
                                              for col in ['below_diff', 'above_diff']), flush=True)
    discrete = calculate(list(challenges(local)))
    save(discrete, 'transverse_gd.csv')
