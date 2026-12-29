"""Enumerate small renaming orbits and check the sharp mask-specific linear risk."""

from itertools import permutations, product
import numpy as np
from .algebra import labels, permutation, table, spectrum, FAMILIES
from .lookup import projector
from .shrinking import save


def orbit(y):
    """All independent permutations in all slots, with multiplicity."""
    q = len(y)
    perms = np.array(list(permutations(range(q))))
    which = np.array(list(product(range(len(perms)), repeat=y.ndim)))
    x = np.indices(y.shape).reshape(y.ndim, -1)
    idx = tuple(perms[which[:, i, None], r[None, :]] for i, r in enumerate(x))
    return (np.eye(q) - 1 / q)[y[idx]]


def masks(q, k):
    n = q**k
    if n <= 9:
        for m in range((1 << n) - 1):
            yield ((m >> np.arange(n)) & 1).astype(bool)
    else:
        rng = np.random.default_rng([716, q, k])
        for size in (1, n // 4, n // 2, n - 1):
            keep = np.zeros(n, bool)
            keep[rng.permutation(n)[:size]] = True
            yield keep
        # A full line and a plane deliberately introduce linear dependencies.
        yield np.arange(n) < q
        if k > 2:
            yield np.arange(n) < n // q


def check(y, name):
    q = len(y)
    k = y.ndim
    n = q**k
    d = (q - 1) ** k
    h = orbit(y)
    p = projector(q, k)
    c = np.eye(q) - 1 / q
    samples = h.reshape(len(h), -1)
    K = np.kron(p, c) * n / (d * q)
    mean_err = np.max(abs(samples.mean(0)))
    cov_err = np.max(abs(samples.T @ samples / len(h) - K))
    rng = np.random.default_rng([711, q, k])
    # Full covariance and contractions of the third moment against eight fixed arrays.
    t = rng.standard_normal((8, n, q))
    values = samples @ t.reshape(8, -1).T
    empirical = (values**3).mean(0)
    expected = np.zeros(8)
    if q > 2:
        diag = (q - 1) * (q - 2) / q**2
        expected = np.sum((p @ t @ c) ** 3, axis=(1, 2)) / (q * diag**k)
    third_err = np.max(abs(empirical - expected))
    worst = 0.0
    examples = dependent = 0
    for s in masks(q, k):
        observed = p[np.ix_(s, s)]
        if s.any():
            r = np.linalg.matrix_rank(observed, tol=1.0e-9, hermitian=True)
            w = p[np.ix_(~s, s)] @ np.linalg.pinv(observed, rcond=1e-10, hermitian=True)
            prediction = w @ h[:, s, :]
        else:
            r = 0
            prediction = np.zeros_like(h)
        loss = np.mean((prediction - h[:, ~s, :]) ** 2) * q / (1 - 1 / q)
        formula = n / (n - s.sum()) * (1 - r / d)
        worst = max(worst, abs(loss - formula))
        examples += 1
        dependent += int(r < s.sum())
    assert max(mean_err, cov_err, worst) < 1.0e-10 and third_err < 1.0e-9
    return dict(
        task=name,
        q=q,
        k=k,
        permutations=len(h),
        tested_masks=examples,
        dependent=dependent,
        max_mean_error=mean_err,
        max_covariance_error=cov_err,
        max_third_error=third_err,
        max_risk_error=worst,
    )


def repetition(y):
    """Repeat a prefix collision at a second suffix. All four indices sampled with replacement."""
    q = len(y)
    rows = y.reshape(-1, q)
    agreements = (rows[:, None, :] == rows[None, :, :]).sum(-1)
    return np.sum(agreements**2) / (q * np.sum(agreements))


def collision_grid():
    for name, order in product(FAMILIES, ("left", "right")):
        p = permutation(name)
        y = labels(table(p), order)
        direct = repetition(y)
        t = spectrum(p, order)
        predicted = (1 + np.sum(t**4)) / len(p)
        assert direct == predicted
        yield dict(
            task=name,
            order=order,
            rank=int((t != 0).sum()),
            fourth=np.sum(t**4),
            repeat_probability=direct,
            spectral_prediction=predicted,
            other_cut=repetition(y.transpose(2, 1, 0)),
        )


def small():
    for q, k in product((2, 3, 4), (2, 3)):
        x = np.indices((q,) * k)
        yield check(x.sum(0) % q, "cyclic")
        if q == 4:
            yield check(np.bitwise_xor.reduce(x, axis=0), "bits")


if __name__ == "__main__":
    save(list(small()), "label_moments.csv")
    save(list(collision_grid()), "collisions.csv")
