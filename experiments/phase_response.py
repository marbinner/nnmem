"""Study 11. Integrate the squared first gradient for two Gaussian initialization laws."""

from collections import defaultdict
from math import comb
import numpy as np
from .shrinking import save
from .encoding import enc4

LENGTHS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32)


def independent(k, extra, precision=75):
    """Exact finite sum using high precision for the last alternating difference."""
    from mpmath import mp

    with mp.workdps(precision):
        v = k * k + mp.mpf(k) * (2 + int(extra)) / 4
        total = mp.mpf(0)
        for r in range(k + 1):
            dot = v - r
            root = mp.sqrt(r * (2 * v - r))
            nonlinear = (root - dot * mp.atan2(root, dot)) / (2 * mp.pi)
            total += (-1) ** r * comb(k, r) * nonlinear
        return float(total / 4**k)


def count_phase(k, extra, alternate=False):
    """Histogram Fourier mass for each sum of integer sign vectors.

    In even slots of the alternating law first invert the uniform symbol,
    so it contributes the opposite phase and the negative of its coordinates.
    """
    dim = 2 + int(extra)
    table = [enc4(g)[:dim] for g in range(4)]
    vals = {(0,) * dim: 1.0 + 0j}
    for j in range(k):
        s = -1 if alternate and j % 2 else 1
        out = defaultdict(complex)
        for x, c in vals.items():
            for g, y in enumerate(table):
                new = tuple(a + b * s for a, b in zip(x, y))
                out[new] += c * (1j ** ((s * g) % 4)) / 4
        vals = {x: c for x, c in out.items() if c}
    return vals


def shared(k, extra, alternate=False, batch=48):
    """Integrate out the Gaussian weights. Affine kernel terms vanish for k>=2."""
    assert 2 <= k <= 32
    hist = count_phase(k, extra, alternate)
    num = len(hist)
    x = np.c_[np.asarray(list(hist), np.int64), np.full(num, 2 * k, dtype=np.int64)]
    masses = np.array(list(hist.values()), np.clongdouble)
    energy = (x * x).sum(1)
    total = np.longdouble(0)
    absolute = np.longdouble(0)
    for start in range(0, num, batch):
        sl = slice(start, start + batch)
        dot = x[sl] @ x.T
        det = energy[sl, None] * energy - dot * dot
        assert det.min() >= 0
        root = np.sqrt(det.astype(np.longdouble))
        kernel = root - dot * np.arctan2(root, dot)
        pair = masses.real[sl, None] * masses.real + masses.imag[sl, None] * masses.imag
        terms = kernel * pair
        total += terms.sum()
        absolute += np.abs(terms).sum()
    # Integer preactivation coordinates were doubled. The kernel scales by four.
    scale = 8 * np.arccos(np.longdouble(-1))
    assert total > 0
    return float(total / scale), num, float(absolute / total)


def results():
    for k in LENGTHS:
        for extra in (False, True):
            ind = independent(k, extra)
            assert ind == independent(k, extra, precision=110)
            base, count, cancel = shared(k, extra)
            alt, n, ratio = shared(k, extra, True) if k <= 16 else (None, None, None)
            yield dict(
                k=k,
                encoding="three" if extra else "two",
                iid=ind,
                shared=base,
                squared_gradient_ratio=base / ind,
                nonzero_bins=count,
                absolute_ratio=cancel,
                alternating=alt,
                alternating_bins=n,
                alternating_absolute_ratio=ratio,
            )


if __name__ == "__main__":
    rows = []
    for result in results():
        rows.append(result)
        print(result, flush=True)
    save(rows, "phase_response.csv")
