"""Fast exact interpolation in three centered count variables on C4.

For n=k-1 the grid is x_0+x_1+x_2<=n with x_i>=0 integers. We use
separable univariate finite differences followed by a linear substitution,
then apply the transposed computation. No matrix inversion is needed.
"""

from collections import defaultdict
from math import comb, factorial, gcd, lcm


def univariate(n):
    """Binomial inversion and conversion to ordinary powers (common scale)."""
    delta = [
        [(-1) ** (i - j) * comb(i, j) if j <= i else 0 for j in range(n + 1)]
        for i in range(n + 1)
    ]
    pol = [[0] * (n + 1) for _ in range(n + 1)]
    coefficients = [1]
    for i in range(n + 1):
        factor = 4 ** (n - i) * (factorial(n) // factorial(i))
        for j, value in enumerate(coefficients):
            pol[j][i] = value * factor
        # Multiply by u+n-4i for the next falling factorial.
        coefficients = [
            b + (n - 4 * i) * a for a, b in zip(coefficients + [0], [0] + coefficients)
        ]
    return delta, pol


def along(x, n, axis, matrix, adjoint):
    """Apply a triangular operation on parallel lines in the simplex."""
    out = {}
    for index in x:
        if index[axis]:
            continue
        length = n - sum(index) + 1
        fiber = [index[:axis] + (i,) + index[axis + 1 :] for i in range(length)]
        values = [x[key] for key in fiber]
        for j, key in enumerate(fiber):
            if adjoint:
                out[key] = sum(v * matrix[i][j] for i, v in enumerate(values))
            else:
                out[key] = sum(v * c for v, c in zip(values, matrix[j]))
    return out


def substitute(x, i, j, sign, adjoint):
    """Replace variable i by variable i + sign * variable j."""
    y = defaultdict(int)
    for powers, v in x.items():
        update = list(powers)
        total = 0
        for r in range(powers[i] + 1):
            coefficient = comb(powers[i], r) * sign**r
            if adjoint:
                total += coefficient * x[tuple(update)]
            else:
                y[tuple(update)] += coefficient * v
            update[i] -= 1
            update[j] += 1
        if adjoint:
            y[powers] = total
    return dict(y)


def transform(x, n, adjoint=False):
    """Apply M times inverse evaluation, or its transpose. M=(4^n n!)^3."""
    ops = [(along, (n, axis, mat)) for mat in univariate(n) for axis in range(3)]
    ops += [
        (substitute, (1, 0, -1)),
        (substitute, (2, 0, -1)),
        (None, ()),
        (substitute, (0, 1, 1)),
        (substitute, (0, 2, 1)),
    ]
    for op, args in reversed(ops) if adjoint else ops:
        if op is None:
            x = {e: v << (e[1] + e[2]) for e, v in x.items()}
        else:
            x = op(x, *args, adjoint)
    return x


def diagonal(alpha, k):
    r = sum(alpha)
    a, b, _ = alpha
    return comb(k, r) * (3 ** (k - r) - (-1) ** (k - r)) * comb(r, a) * comb(r - a, b)


def fast_cyclic_four(hs, rhs, k):
    """Solve K w = rhs exactly via two triangular polynomial transforms."""
    n = k - 1
    points = [h[:3] for h in hs]
    diag = {e: diagonal(e, k) for e in points}
    d = lcm(*diag.values())
    denom = d * (4**n * factorial(n)) ** 6
    cols = []
    for col in zip(*rhs):
        a = transform(dict(zip(points, col, strict=True)), n)
        b = {e: v * (d // diag[e]) for e, v in a.items()}
        c = transform(b, n, adjoint=True)
        cols.append([c[e] for e in points])
    g = gcd(denom, *(z for col in cols for z in col))
    return denom // g, [[v // g for v in row] for row in zip(*cols)]
