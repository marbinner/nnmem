"""Study 10. Finite-alphabet powers of linear forms and a cyclic width gap.

All certificates and forward checks use integer arithmetic.
"""

from fractions import Fraction
from math import comb, lcm

import numpy as np

from .shrinking import save
from .simplex import fast_cyclic_four

PANEL = [(3, 6), (5, 4), (8, 3)] + [
    (4, k) for k in (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32)
]


def enc4(g):
    """First two signs determine g. The third sign is their product."""
    u = (1, -1, -1, 1)[g]
    v = (1, 1, -1, -1)[g]
    return u, v, u * v


def lower(k, width):
    """Fraction of unit energy necessarily left in the error."""
    return Fraction(sum(max(0, comb(k, r) - width) for r in range(k + 1)), 2**k)


def upper(q, k):
    if k < 1 or q < 2:
        raise ValueError("Use a nontrivial alphabet and a positive length")
    return k if q == 2 else q * comb(k + q - 2, q - 1)


def histograms(n, q):
    if q == 1:
        yield (n,)
        return
    for count in range(n + 1):
        for rest in histograms(n - count, q - 1):
            yield (count,) + rest


def solve(matrix, rhs):
    """Return a common denominator and a matrix of integer numerators.

    Leading principal minors are positive here, so fraction-free elimination
    requires no pivot exchanges. A small reference solver keeps tests portable.
    """
    n, p = len(matrix), len(rhs[0])
    rows = [r + y for r, y in zip(matrix, rhs, strict=True)]
    last = 1
    for j in range(n - 1):
        pivot = rows[j][j]
        assert pivot > 0
        for i in range(j + 1, n):
            factor = rows[i][j]
            for c in range(j + 1, n + p):
                num = pivot * rows[i][c] - factor * rows[j][c]
                rows[i][c], remainder = divmod(num, last)
                assert not remainder
        last = pivot
    out = [[None] * p for _ in rows]
    for i in reversed(range(n)):
        for c in range(p):
            s = sum(rows[i][j] * out[j][c] for j in range(i + 1, n))
            out[i][c] = Fraction(rows[i][n + c] - s, rows[i][i])
    den = lcm(*(v.denominator for row in out for v in row))
    return den, [[int(v * den) for v in row] for row in out]


def kernel(q, k, hs):
    return [
        [
            (s + q - 1) ** k - (s - 1) ** k
            for s in (q * sum(a * b for a, b in zip(x, h)) - (k - 1) ** 2 for h in hs)
        ]
        for x in hs
    ]


def weights(q, k, fast=True):
    """Readout for q*indicator(cyclic sum = 0)-1. Rotate it for other outputs."""
    if q < 3 or k < 1:
        raise ValueError("This construction uses q>=3 and k>=1")
    hs = list(histograms(k - 1, q))
    rhs = []
    for h in hs:
        z = sum(i * t for i, t in enumerate(h)) % q
        rhs.append([q * int((z + a) % q == 0) - 1 for a in range(q)])
    if q == 4 and fast:
        den, w = fast_cyclic_four(hs, rhs, k)
    else:
        den, w = solve(kernel(q, k, hs), rhs)
    assert all(sum(row) == 0 for row in w)
    return hs, den, w


def confirm(q, k, fast=True):
    """Check actual forward outputs for every first symbol and tail histogram.

    Evaluate both branches from the centered lookups instead of reusing
    the interpolation matrix. Reindexing the first symbol covers each of the
    q output components of the centered one-hot target.
    """
    hs, den, w = weights(q, k, fast)
    checked = worst = 0
    rows = [(row, sum(row), sum(map(abs, row))) for row in w]
    # Use a table of exact integer powers. Indices below 3(k-1)^2+3 for q=4.
    n = k - 1
    powers = [((s + q - 1) ** k, (s - 1) ** k) for s in range(-n * n, (q - 1) * n * n + 1)]
    dot = q * np.asarray(hs, dtype=np.int64)
    # A simultaneous cyclic shift of each tail symbol permutes the neuron
    # indices. Check this action on the weights before reducing the grid.
    lookup = dict(zip(hs, w))
    for h, row in lookup.items():
        assert lookup[h[-1:] + h[:-1]] == [row[(a + n) % q] for a in range(q)]
    orbits = 0
    for x in hs:
        orbit = {x[j:] + x[:j] for j in range(q)}
        if x != min(orbit):
            continue
        orbits += 1
        z = sum(i * t for i, t in enumerate(x)) % q
        totals = [0] * q
        mass = 0
        for index, (row, net, size) in zip((dot @ x).tolist(), rows):
            same, other = powers[index]
            mass += size * (abs(same) + (q - 1) * abs(other))
            common = net * other
            for b, t in enumerate(row):
                totals[b] += common - t * other + t * same
        worst = max(worst, mass)
        assert totals == [den * (q * int((z + b) % q == 0) - 1) for b in range(q)]
        checked += q * len(orbit)
    assert checked == upper(q, k)
    return dict(
        q=q,
        k=k,
        words=q**k,
        classes=checked,
        tail_orbits=orbits,
        units=len(w) * q,
        denominator_bits=den.bit_length(),
        max_numerator_bits=max(abs(t).bit_length() for row in w for t in row),
        max_error=0,
        cancellation=worst / (den * 2 * (q - 1)),
    )


def bounds(k):
    h = upper(4, k)
    loss = lower(k, h)
    return dict(
        k=k,
        plane_minimum_lower=comb(k, k // 2),
        expanded_sufficient=h,
        error_lower_numerator=loss.numerator,
        error_lower_denominator=loss.denominator,
        error_lower=float(loss),
        fraction_explainable_upper=float(1 - loss),
    )


if __name__ == "__main__":
    rows = []
    for q, k in PANEL:
        row = confirm(q, k, fast=True)
        print(row, flush=True)
        rows.append(row)
    save(rows, "encoding_exact.csv")
    save([bounds(k) for k in range(1, 129)], "encoding_width.csv")
