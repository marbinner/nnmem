"""Independent ball-arithmetic certificate for the C4 centered simplex.

Optional dependency for this calculation only: python-flint==0.8.0.
All counts and inner products below are exact integers. The Gaussian
positive-part kernel is evaluated with Arb, including the final ratios.
"""

from collections import defaultdict
from math import comb
from .shrinking import save


def counts(k):
    """All tail-free symbol histograms, with multiplicity and answer."""
    for i in range(k + 1):
        for j in range(k - i + 1):
            for h in range(k - i - j + 1):
                x = (i, j, h, k - i - j - h)
                weight = comb(k, i) * comb(k - i, j) * comb(k - i - j, h)
                yield x, weight, (j + 2 * h + 3 * x[3]) % 4


def kernel(a, b, c):
    """For a=4 Var(X), b=4 Var(Y), c=4 Cov(X,Y), return E[X_+ Y_+]."""
    from flint import arb

    assert c > 0 and a * b >= c * c
    root = arb(a * b - c * c).sqrt()
    return (root + c * (arb.pi() - (root / c).atan())) / (8 * arb.pi())


def independent(k):
    # Enumerate the matching count. A match contributes phase +1, the sum
    # of all nonmatching phases equals -1 regardless of the reference symbol.
    a = 4 * k * k + 3 * k
    return sum((-1) ** r * comb(k, r) * kernel(a, a, a - 4 * r) for r in range(k + 1)) / 4**k


def shared(k):
    from flint import arb

    rows = [(x, w, t, 3 * k * k + 4 * sum(z * z for z in x)) for x, w, t in counts(k)]
    assert sum(r[1] for r in rows) == 4**k
    numerator = arb(0)
    pairs = 0
    for x, weight, phase, a in rows:
        # Simultaneously rotating the two lists preserves both the kernel
        # and the phase difference. Include the full orbit multiplicity.
        orbit = {x[j:] + x[:j] for j in range(4)}
        if x != min(orbit):
            continue
        pairs += len(orbit) * weight * 4**k
        mass = defaultdict(int)
        for y, w, t, b in rows:
            re = (1, 0, -1, 0)[(phase - t) % 4]
            if re:
                c = 3 * k * k + 4 * sum(i * j for i, j in zip(x, y))
                mass[b, c] += re * w
        part = arb(0)
        for (b, c), n in mass.items():
            if n:
                part += n * kernel(a, b, c)
        numerator += len(orbit) * weight * part
    assert pairs == 16**k
    return numerator / pairs


def verify(k):
    from flint import ctx

    with ctx.workprec(224):
        a = independent(k)
        b = shared(k)
        ratio = b / a
        out = dict(k=k, bits=224)
        for name, value in [("iid", a), ("shared", b), ("ratio", ratio)]:
            # Report a conservative integer interval times 10^exponent.
            from math import log10, floor

            exponent = floor(log10(float(value))) - 12
            scale = 10 ** abs(exponent)
            scaled = value * scale if exponent < 0 else value / scale
            lo = floor(float(scaled)) - 1
            assert scaled > lo and scaled < lo + 3
            out[name + "_lo"] = lo
            out[name + "_hi"] = lo + 3
            out[name + "_exponent"] = exponent
        return out


if __name__ == "__main__":
    rows = []
    for k in (2, 4, 8, 12, 16, 20, 24, 32):
        rows.append(verify(k))
        print(rows[-1], flush=True)
    save(rows, "phase_certificates.csv")
