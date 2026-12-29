"""Study 06d. Which rule is recovered after readout regularization?"""

from itertools import product
from collections import defaultdict

import numpy as np

from .algebra import labels, permutation, table
from .table_fit import TableConfig, train_mask, train
from .rare import alternatives, metrics
from .shrinking import save


def task():
    p = permutation("quarter")
    linear = permutation("linear")
    x, y, z = np.indices((16, 16, 16))
    simpler = x ^ linear[y ^ p[z]]
    original = labels(table(p), "right")
    assert (simpler != original).sum() == 768
    return original, simpler


def intervention(kind, mask, seed):
    original, simpler = task()
    if kind == "unchanged":
        return original
    y = original.copy()
    y[mask] = simpler[mask]
    if kind == "replace":
        return y
    diff = original ^ simpler
    idx = np.flatnonzero(mask & (diff != 0))
    changes = diff.ravel()[idx]
    if kind == "move":
        idx = np.random.default_rng([609, seed]).choice(
            np.flatnonzero(mask), len(idx), replace=False
        )
    elif kind != "shuffle":
        raise ValueError(kind)
    y.ravel()[idx] ^= np.random.default_rng([610, seed]).permutation(changes)
    return y


def single(cfg, kind):
    original, simpler = task()
    exc = original != simpler
    mask = train_mask(cfg, len(original))
    vals = intervention(kind, mask, cfg.seed)
    _, _, w = train(cfg, values=vals, keep_weights=True)
    predictions, diagnostics = alternatives(w, mask, vals[mask])
    for method, arr in predictions.items():
        guess = arr.argmax(-1).reshape(mask.shape)
        right = guess == original
        follows = guess == simpler
        yield dict(
            seed=cfg.seed,
            fraction=cfg.fraction,
            labels=kind,
            method=method,
            train_exceptions=exc[mask].sum(),
            test_exceptions=exc[~mask].sum(),
            match_observed_exceptions=(guess == vals)[mask & exc].mean(),
            test_common_acc=right[~mask & ~exc].mean(),
            test_exception_acc=right[~mask & exc].mean(),
            test_exception_rival=follows[~mask & exc].mean(),
            test_rival=follows[~mask].mean(),
            **diagnostics,
            **metrics(arr, mask, vals),
        )


def run():
    for seed, fraction in product(range(6200, 6216), (0.25, 0.5)):
        cfg = TableConfig("quarter", "right", "product", 64, seed, fraction, 600)
        kinds = (
            ["unchanged", "replace", "shuffle", "move"] if fraction == 0.25 else ["unchanged"]
        )
        for name in kinds:
            yield from single(cfg, name)
        if fraction == 0.5:
            print("Finished", seed, flush=True)


def summary(rows):
    cols = (
        "train_acc",
        "train_error",
        "test_acc",
        "test_error",
        "low",
        "match_observed_exceptions",
        "test_common_acc",
        "test_exception_acc",
        "test_exception_rival",
        "test_rival",
    )
    by = defaultdict(list)
    for r in rows:
        by[r["fraction"], r["labels"], r["method"]].append(r)
    for (fraction, kind, method), g in by.items():
        assert len(g) == 16
        yield dict(
            fraction=fraction,
            labels=kind,
            method=method,
            **{key: np.mean([r[key] for r in g]) for key in cols},
        )


if __name__ == "__main__":
    rows = list(run())
    save(rows, "simple_rule.csv")
    save(list(summary(rows)), "simple_rule_summary.csv")
