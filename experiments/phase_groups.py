"""Study 11. Exhaustive tests of centered Fourier encodings on small abelian groups.

Lengths grow in the theory. The alphabet size and input vocabulary are fixed.
Everything here uses exact arithmetic for a finite list of toy alphabets.
"""

from collections import Counter
from functools import lru_cache
from itertools import product
from math import gcd, lcm, prod
from .shrinking import save


def factors(n):
    p = 2
    out = []
    while p * p <= n:
        while n % p == 0:
            n //= p
            out.append(p)
        p += 1
    if n > 1:
        out.append(n)
    return out


@lru_cache(None)
def cyclotomic(d):
    """Ascending coefficients by dividing out the factors for proper divisors."""
    if d < 1:
        raise ValueError(d)
    poly = [-1] + [0] * (d - 1) + [1]
    for r in range(1, d):
        if d % r:
            continue
        f = cyclotomic(r)
        quotient = [0] * (len(poly) - len(f) + 1)
        for j in reversed(range(len(quotient))):
            c = poly[j + len(f) - 1]
            quotient[j] = c
            for i, t in enumerate(f):
                poly[j + i] -= c * t
        assert not any(poly)
        poly = quotient
    return tuple(poly)


@lru_cache(None)
def powers(d):
    """Integer coefficients of the powers of a primitive root in the power basis."""
    poly = cyclotomic(d)
    running = [1] + [0] * (len(poly) - 2)
    out = []
    for _ in range(d):
        out.append(tuple(running))
        high = running[-1]
        running = [a - high * b for a, b in zip([0] + running[:-1], poly)]
    assert tuple(running) == out[0]
    return tuple(out)


def characters(group):
    """Character tables as integer phase indices with common denominator m."""
    points = list(product(*map(range, group)))
    m = lcm(*group)
    return m, [
        tuple(sum(a * b * (m // q) for a, b, q in zip(x, y, group)) % m for y in points)
        for x in points
    ]


def orbits(group):
    m, chars = characters(group)
    available = set(chars[1:])
    while available:
        name = min(available)
        scale = gcd(m, *name)
        d = m // scale
        phases = tuple(t // scale for t in name)
        orbit = {tuple(t * j % m for t in name) for j in range(1, d) if gcd(j, d) == 1}
        assert orbit <= available
        available -= orbit
        rows = tuple(zip(*(powers(d)[j] for j in phases)))
        assert len(rows) == len(orbit)
        yield d, phases, rows


def basis(matrix):
    """Z-basis of integer vectors r with matrix @ r=0, using column Euclid.

    Inputs have independent rows. The column operations on the augmented
    identity track the integer vectors, with no division of kernel columns.
    """
    q = len(matrix[0])
    cols = [list(c) + [int(i == j) for j in range(q)] for i, c in enumerate(zip(*matrix))]
    for i in range(len(matrix)):
        for j in range(i + 1, q):
            while cols[j][i]:
                r = cols[i][i] // cols[j][i]
                cols[i], cols[j] = cols[j], [a - r * b for a, b in zip(cols[i], cols[j])]
        assert cols[i][i]
    return [c[len(matrix) :] for c in cols[len(matrix) :]]


def survivors(group, selection, chars=None):
    """Directly test every target frequency on an integer basis of equal-sum relations."""
    q = prod(group)
    m, chi = characters(group) if chars is None else chars
    rows = [(1,) * q] + [r for _, _, block in selection for r in block]
    relations = basis(rows)
    left = [
        i
        for i, c in enumerate(chi)
        if all(sum(a * b for a, b in zip(c, r)) % m == 0 for r in relations)
    ]
    assert q % len(left) == 0
    return left, relations


def compatible_size_bound(group, orders):
    counts = Counter()
    for d in orders:
        ps = factors(d)
        if len(set(ps)) == 1:
            counts[ps[0]] += 1
    # Order-2 channels alone can see at most the elementary quotient G/2G.
    counts[2] -= max(0, orders.count(2) - sum(q % 2 == 0 for q in group))
    return prod(p ** min(counts[p], a) for p, a in Counter(factors(prod(group))).items())


def minimum(group):
    return 2 * len(factors(prod(group))) - sum(q % 2 == 0 for q in group)


def check_group(group):
    q = prod(group)
    chars = characters(group)
    available = list(orbits(group))
    assert len(available) <= 16
    best = q
    minimum_count = 0
    injective = all_count = lost = 0
    histogram = Counter()
    for mask in range(1 << len(available)):
        sel = [a for i, a in enumerate(available) if mask >> i & 1]
        orders = [d for d, _, _ in sel]
        cost = sum(1 if d == 2 else 2 for d in orders)
        left, _ = survivors(group, sel, chars)
        lim = compatible_size_bound(group, orders)
        assert lim % len(left) == 0
        if len(group) == 1:
            assert len(left) == lim
        if len(left) < lim:
            lost += 1
        histogram[len(left)] += 1
        distinct = len(set(zip(*(a[1] for a in sel)))) if sel else 1
        injective += distinct == q
        if len(left) == q:
            assert distinct == q
            all_count += 1
            if cost < best:
                best = cost
                minimum_count = 0
            minimum_count += cost == best
    assert best == minimum(group)
    return dict(
        group="x".join(f"C{d}" for d in group),
        q=q,
        orbits=len(available),
        subsets=2 ** len(available),
        injective=injective,
        all_compatible=all_count,
        strict_bound=lost,
        min_real_width=best,
        optimal_sets=minimum_count,
        size_counts=" ".join(f"{d}={v}" for d, v in sorted(histogram.items())),
    )


def groups():
    for n in (*range(2, 17), 18, 20, 24, 30, 36, 48, 60):
        yield (n,)
    for a in (
        (2, 2),
        (4, 2),
        (2, 2, 2),
        (3, 3),
        (6, 2),
        (8, 2),
        (4, 4),
        (4, 2, 2),
        (6, 3),
        (10, 2),
        (12, 2),
        (5, 5),
        (9, 3),
        (16, 2),
        (8, 4),
        (4, 3, 3),
        (2, 2, 2, 2),
    ):
        if len(list(orbits(a))) <= 16:
            yield a


if __name__ == "__main__":
    rows = []
    for group in groups():
        row = check_group(group)
        print(row, flush=True)
        rows.append(row)
    save(rows, "phase_groups.csv")
