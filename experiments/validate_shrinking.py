"""Independent checks with the full Jacobian and an implicit flow solver."""
from math import sqrt
import numpy as np
from scipy.integrate import solve_ivp
from .shrinking import flow, observations, quartet, save


def predictions(x, params, bias):
    a, p, q = params.reshape(3, -1)
    h = np.tanh(x @ np.stack((p, q)) + bias)
    dh = a*(1 - h**2)
    root = sqrt(len(a))
    jac = np.hstack((h, x[:, :1]*dh, x[:, 1:]*dh))/root
    return h @ a/root, jac


def hessian(x, y, params, bias):
    """Full loss Hessian, including the residual times the output Hessian."""
    a, p, q = params.reshape(3, -1)
    m = len(a)
    f, jac = predictions(x, params, bias)
    out = jac.T @ jac/2
    units = np.arange(m)
    for row, err in zip(x, (f-y)/(2*sqrt(m))):
        h = np.tanh(row[0]*p+row[1]*q+bias)
        g = err*(1-h**2)
        hh = -2*g*h*a
        for r in range(2):
            j = units + m*(r+1)
            out[units, j] += row[r]*g
            out[j, units] += row[r]*g
            for s in range(2):
                out[j, units+m*(s+1)] += row[r]*row[s]*hh
    return out


def full_time(p, q, delta, b, flip, tol=3e-8):
    x, y = observations(delta, flip)
    start = np.concatenate((np.zeros_like(p), p, q))

    def rhs(t, params):
        f, jac = predictions(x, params, b)
        return jac.T @ (y - f)/2

    def event(t, params):
        f = predictions(x, params, b)[0]
        return np.mean((f - y)**2) - .05

    event.terminal = True
    event.direction = -1
    sol = solve_ivp(rhs, (0., 1.e7), start, method='Radau', rtol=tol,
                    atol=tol*.01, events=event, jac=lambda t, u: -hessian(x, y, u, b))
    if sol.status != 1:
        raise RuntimeError(sol.message)
    return sol.t_events[0][0]


if __name__ == "__main__":
    rows = []
    for seed in (3030, 3031):
        for width in (4, 16):
            p, q = quartet(seed, width)
            for j in (4, 6, 10, 14, 22, 30):
                delta = 2.**-j
                for b in (delta**.75, sqrt(delta/sqrt(width))):
                    for flip in (False, True):
                        exact, lazy, _, _ = flow(p, q, delta, b, flip)
                        tight, *_ = flow(p, q, delta, b, flip, tol=3.e-11)
                        direct = full_time(p, q, delta, b, flip) if j<=10 else None
                        rows.append(dict(seed=seed, width=width, j=j, bias=b,
                                         problem='AB'[flip], reduced_time=exact,
                                         tight_time=tight, direct_time=direct))
    save(rows, 'shrinking_checks.csv')
    for key in ('tight_time', 'direct_time'):
        err = [abs(r[key]/r['reduced_time'] - 1) for r in rows if r[key] is not None]
        print(key, len(err), 'cases, maximum relative error', max(err))
