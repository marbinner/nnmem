"""Study 12. Fixed-budget estimation of the highest-order tensor interaction."""

from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb

import numpy as np

from .below_chance import full_interaction
from .operations import answers, rename
from .panels import read_panel, run_panel, check_keys
from .references import TASKS, difference, fit
from .shrinking import save
from .table_fit import TableConfig, target_from_labels, train_mask
from .unseen import scores

SEEDS = range(7500, 7512)
SIZES = (1, 2, 4, 8, 15, 30, 60, 225)
TRIALS = 4
FILE = "query_budget.csv"


def envelope(q, k, size):
    """Exact sharp bounds if each projection is balanced or injective."""
    ell = q - 1
    counts = [min(size, ell**s) for s in range(k + 1)]
    calls = sum(comb(k, s) * n for s, n in enumerate(counts))
    energy = sum(Fraction(comb(k, s), n) for s, n in enumerate(counts))
    alpha = Fraction(ell, q) ** k
    return dict(
        calls=calls,
        leverage=1 / energy,
        unbiased=alpha * energy - 1,
        shrunk=1 - 1 / (alpha * energy),
    )


def slots(q, k, size):
    """Indices in the lists of q-1 alternatives, before randomization."""
    ell = q - 1
    if 1 <= size <= ell:
        yield from ((a,) * k for a in range(size))
    elif k == 3 and ell % 2 and size <= ell**2 and size % ell == 0:
        for t, a in product(range(size // ell), range(ell)):
            yield (a, (a + t) % ell, (a + 2 * t) % ell)
    elif size <= ell**k and size % ell ** (k - 1) == 0:
        for t in range(size // ell ** (k - 1)):
            for prefix in product(range(ell), repeat=k - 1):
                yield (*prefix, (sum(prefix) + t) % ell)
    else:
        raise ValueError("No design implemented for this size")


def alternatives(q, k, seed, trial):
    rng = np.random.default_rng([1201, seed, trial])
    return np.stack([rng.permutation(np.arange(1, q)) for _ in range(k)])


def design(perms, size):
    """Compress duplicate calls. Weights include the unbiased factor alpha."""
    k = len(perms)
    q = perms.shape[1] + 1
    rows = np.array(list(slots(q, k, size)))
    assert len(rows) == size
    values = perms[np.arange(k), rows]
    weights = defaultdict(int)
    for mask in product((0, 1), repeat=k):
        sign = (-1) ** sum(mask)
        for offset in map(tuple, values * np.asarray(mask)):
            weights[offset] += sign
    law = envelope(q, k, size)
    assert len(weights) == law["calls"]
    assert Fraction(sum(b * b for b in weights.values()), size**2) == 1 / law["leverage"]
    factor = ((q - 1) / q) ** k / size
    return {delta: c * factor for delta, c in weights.items()}


def one_query(predict, x, q, weights):
    """Call the frozen function exactly once at each required location."""
    y = 0.0
    for delta, c in weights.items():
        point = tuple((a + b) % q for a, b in zip(x, delta, strict=True))
        y = y + c * np.asarray(predict(point), dtype=np.float64)
    return y


def batch(field, weights):
    """All grid locations in parallel using identical per-query offsets."""
    out = np.zeros_like(field, dtype=np.float64)
    axes = tuple(range(field.ndim - 1))
    for delta, c in weights.items():
        out += c * np.roll(field, tuple(-a for a in delta), axis=axes)
    return out


def sample_lists(q, seed, trial):
    rng = np.random.default_rng([1202, seed, trial])
    return rng.integers(q, size=(15, 3)), alternatives(q, 3, seed, trial)


def diagnose(f, y, mask, seed):
    q = len(mask)
    y = target_from_labels(y, q, np.float64)
    f = f.astype(np.float64)
    f -= f.mean(-1, keepdims=True)
    high = full_interaction(f)
    power = np.sum(high**2)
    assert power > 0
    accuracies = dict(
        train=scores(f[mask], y[mask])["acc"],
        raw=scores(f[~mask], y[~mask])["acc"],
        full=scores(high[~mask], y[~mask])["acc"],
    )

    def measure(trial, name, size, calls, est, risk):
        return dict(
            trial=trial,
            design=name,
            size=size,
            calls=calls,
            **accuracies,
            accuracy=scores(est[~mask], y[~mask])["acc"],
            distance=np.sum((est - high) ** 2) / power,
            shrunk_distance=np.sum((est / (1 + risk) - high) ** 2) / power,
            distance_prediction=risk,
            shrunk_prediction=risk / (1 + risk),
        )

    for trial in range(TRIALS):
        iid, perms = sample_lists(q, seed, trial)
        baseline = sum(difference(f, a) for a in iid) / len(iid)
        yield measure(trial, "iid", len(iid), 1 + 7 * len(iid), baseline, 7 / len(iid))
        for size in SIZES:
            weights = design(perms, size)
            est = batch(f, weights)
            x = (seed % q, trial % q, (seed + trial) % q)
            np.testing.assert_allclose(
                est[x], one_query(lambda u: f[u], x, q, weights), atol=1e-11, rtol=1e-11
            )
            law = envelope(q, 3, size)
            yield measure(trial, "distinct", size, len(weights), est, float(law["unbiased"]))


def single(seed, task):
    cfg = TableConfig(task, "left", "relu", 256, seed, 0.25, 600)
    mask = train_mask(cfg, 16)
    rows = np.indices(mask.shape).reshape(3, -1).T
    y = rename(answers(task, seed), seed)
    first, f = fit("relu", seed, rows, y[mask], mask)
    for record in diagnose(f, y, mask, seed):
        yield dict(first_perfect=first, **record)


def settings():
    return [dict(seed=s, task=t) for s, t in product(SEEDS, TASKS)]


def summarize(rows):
    plans = [
        dict(trial=i, design=name, size=m)
        for i in range(TRIALS)
        for name, m in (("iid", 15), *(("distinct", m) for m in SIZES))
    ]
    check_keys(rows, [dict(**cfg, **p) for cfg, p in product(settings(), plans)], 1)
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["design"], int(r["size"])].append(r)
    for (task, name, m), group in groups.items():
        fixed = {}
        for key in ("calls", "distance_prediction", "shrunk_prediction"):
            value = {r[key] for r in group}
            assert len(value) == 1
            fixed[key] = value.pop()
        vals = {}
        for key in ("train", "raw", "full", "accuracy", "distance", "shrunk_distance"):
            per_seed = (
                np.array([float(r[key]) for r in group]).reshape(len(SEEDS), TRIALS).mean(1)
            )
            assert np.isfinite(per_seed).all()
            vals[key] = np.mean(per_seed)
            vals[key + "_sd"] = np.std(per_seed, ddof=1)
        yield dict(
            task=task, design=name, size=m, seeds=len(SEEDS), trials=TRIALS, **fixed, **vals
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    a = parser.parse_args()
    if a.summarize:
        rows = read_panel(FILE)
    else:
        rows = run_panel(FILE, settings(), single, TRIALS * (len(SIZES) + 1), a.resume)
    save(list(summarize(rows)), "query_budget_summary.csv")
