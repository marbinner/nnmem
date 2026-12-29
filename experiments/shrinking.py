"""Study 03. Exact reduced tanh flow and initialization-kernel comparison.

Run from the repository root with python -m experiments.shrinking.
"""
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from math import log, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp

OUT = Path(__file__).resolve().parents[1] / "results"
H = 1 - sqrt(.05)
WIDTHS = (4, 16, 64)
SEEDS = range(3000, 3008)
EXPONENTS = (6, 10, 14, 18, 22, 26, 30)
POWERS = (.25, .5, .75, 1., 1.25)
CONSTANTS = (.5, 1., 2.)


def quartet(seed, width):
    if width <= 0 or width % 4:
        raise ValueError("The width must be a positive multiple of four")
    rng = np.random.default_rng(seed)
    p = np.repeat(rng.uniform(.25, 1., width // 4), 4)
    q = np.repeat(rng.uniform(.5, 1.5, width // 4), 4)
    p.reshape(-1, 4)[:, 1::2] *= -1
    q.reshape(-1, 4)[:, 2:] *= -1
    return p, q


def observations(delta, flipped):
    c = sqrt(1 - delta**2)
    x = np.array([[c, delta], [c, -delta]])
    y = np.array([1., -1.])
    if flipped:
        x[1] *= -1
        y[1] *= -1
    return x, y


def initial_modes(p, q, delta, bias, flipped):
    """Common preactivation u and contrast z. Use absolute z by sign symmetry."""
    u = sqrt(1 - delta**2)*p
    z = delta*q
    if flipped:
        z = z + bias
    else:
        u = u + bias
    return u, np.abs(z)


def psi(sinh2u, z):
    """Exact contrast and derivative. Avoid subtracting nearly equal tanhs."""
    a, b = sinh2u, np.sinh(z)
    d = b*b
    den = 1 + a + d
    phi = b*np.cosh(z)/den
    dz = (1 + a + (1+2*a)*d)/den**2
    return phi, dz, (1+a)/den


def flow(p, q, delta, bias, flipped, tol=2.e-9, method='DOP853', return_weights=False):
    """Return true time, frozen time, terminal residual and function evaluations.

    Instead of directly integrating the stiff common preactivation, integrate
    L from sinh(u)^2 = sinh(u_initial)^2 * exp(-L). The equation is exact.
    Time is rescaled by a constant to avoid extreme integration spans.
    """
    m = len(p)
    root = sqrt(m)
    u0, z0 = initial_modes(p, q, delta, bias, flipped)
    s0 = np.sinh(u0)**2
    # Set a dimensionless clock, independent of the proposed crossover curve.
    scale = delta + root*np.mean(z0**2)
    if not np.any(z0):
        if return_weights:
            raise ValueError('Unreachable target')
        return np.inf, np.inf, 1., 0
    phi0 = psi(s0, z0)[0]
    tangent = -log(1-H)/np.mean(phi0**2)
    # A small multiplicative perturbation in z must remain resolvable.
    unit = np.maximum(z0, 1e-50)
    y0 = np.concatenate((np.zeros(m), z0/unit, np.zeros(m)))

    def state(y):
        a, zn, ell = y.reshape(3, m)
        # ell is nonnegative on the true trajectory. Clip negative trial stages.
        su = s0*np.exp(-np.maximum(ell, 0.))
        ph, dz, ratio = psi(su, unit*zn)
        return a, ph, dz, ratio, a @ ph/root

    def rhs(t, y):
        a, ph, dz, ratio, pred = state(y)
        factor = (1-pred)/scale
        return factor*np.concatenate((
            ph,
            (delta**2 * a/unit)*dz,
            4*(1-delta**2)*a*ph*ratio
        ))

    def event(t, y):
        return state(y)[-1]-H

    event.terminal = True
    event.direction = 1
    result = solve_ivp(rhs, (0., 1e5), y0, rtol=tol, atol=tol*.01, method=method,
                       events=event, first_step=min(scale/8, 1e-3))
    if result.status != 1 or len(result.t_events[0]) != 1:
        raise RuntimeError((m, delta, bias, flipped, result.message))
    final = state(result.y_events[0][-1])[-1]
    crossing = result.t_events[0][-1]*root/scale
    if return_weights:
        a, zn, ell = result.y_events[0][-1].reshape(3, m)
        u = np.arcsinh(np.sinh(u0) * np.exp(-ell/2))
        sgn = np.sign(delta*q + (bias if flipped else 0.))
        pf = (u - (0. if flipped else bias))/sqrt(1-delta**2)
        qf = (sgn*zn*unit - (bias if flipped else 0.))/delta
        return crossing, np.concatenate([a*sgn, pf, qf])
    return crossing, tangent, 1-final, result.nfev


def critical_time(C):
    return quad(lambda f: 1/((1-f)*sqrt(f*f+C**4/4)), 0., H, epsabs=1e-13)[0]


def conditions(width, delta):
    for power in POWERS:
        yield 'power', power, delta**power
    for C in CONSTANTS:
        yield 'critical', C, C*sqrt(delta/sqrt(width))


def run(args):
    width, seed, j = args
    p, q = quartet(seed, width)
    delta = 2.**-j
    rows = []
    for family, param, bias in conditions(width, delta):
        row = dict(width=width, seed=seed, j=j, family=family, parameter=param)
        for key, flip in (('A', False), ('B', True)):
            t, lazy, residual, nfev = flow(p, q, delta, bias, flip)
            if not np.isclose(residual, 1-H, atol=1e-8, rtol=0.):
                raise ArithmeticError("Unresolved crossing")
            row['time_'+key] = f"{t:.12g}"
            row['frozen_'+key] = f"{lazy:.12g}"
        rows.append(row)
    return rows


def save(rows, name):
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    with path.open('w', newline='') as file:
        wr = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    print(f"Wrote {len(rows)} paired measurements to {path.name}")


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for batch in pool.map(run, product(WIDTHS, SEEDS, EXPONENTS)) for row in batch]
    save(rows, 'shrinking_flow.csv')
