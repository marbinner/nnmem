"""Sharp minimum expected absolute contribution for a cyclic power network."""

from itertools import product
from math import comb, factorial
import numpy as np

from .encoding import enc4
from .shrinking import save


def optimum(k):
    if k < 2:
        raise ValueError("Use k >= 2")
    return sum(comb(k, r) * abs(k - 2 * r) ** k for r in range(k + 1)) / (
        2 ** (k / 2) * factorial(k)
    )


def witness(k):
    """One term per sign-coordinate choice and polarization up to overall sign."""
    for choose in product((0, 1), repeat=k):
        z = np.exp(-1j * np.pi * k / 4) * 1j ** sum(choose) / 2 ** (k / 2)
        for tail in product((-1, 1), repeat=k - 1):
            eps = np.array((1,) + tail)
            yield choose, eps, z * eps.prod() / (factorial(k) * 2 ** (k - 1))


def enumerate_witness(k):
    words = np.array(list(product(range(4), repeat=k)))
    data = np.array([enc4(g) for g in range(4)])[words]
    y = 1j ** (words.sum(1) % 4)
    out = np.zeros_like(y)
    mass = np.zeros(len(y))
    count = 0
    for choose, eps, z in witness(k):
        add = z * (data[:, np.arange(k), choose] @ eps) ** k
        out += add
        mass += np.abs(add)
        count += 1
    np.testing.assert_allclose(out, y, atol=5e-12, rtol=0)
    np.testing.assert_allclose(mass.mean(), optimum(k), rtol=5e-12)
    return count, float(np.max(np.abs(out - y))), float(mass.mean())


def record(k):
    units, err, cost = enumerate_witness(k) if k <= 6 else (None, None, None)
    return dict(
        k=k,
        minimum_mass=optimum(k),
        width_lower=2**k if k >= 4 else None,
        witness_width=2 ** (2 * k - 1),
        tested_units=units,
        max_abs_error=err,
        observed_mass=cost,
    )


if __name__ == "__main__":
    save([record(k) for k in range(2, 129)], "cancellation.csv")
