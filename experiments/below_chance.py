"""Study 07. Decompose unseen scores on slot-wise Latin tasks and matched controls."""

import argparse
from collections import defaultdict
from itertools import product
from statistics import mean

import numpy as np

from .algebra import labels, latin, permutation, table
from .composition import operation
from .panels import read_panel, run_panel, check_keys
from .shrinking import save
from .table_fit import MODELS, TableConfig, target_from_labels, train, train_mask

TASKS = ("mixed_right", "mixed_left", "bits", "cyclic", "dihedral", "random")
REGIMES = (("square", 0.005), ("square", 0.025), ("ce", 0.005))
FILE = "below_chance.csv"


def task_labels(task, seed):
    if task.startswith("mixed_"):
        return labels(table(permutation("mixed")), task.split("_")[1])
    if task == "random":
        return (
            np.random.default_rng([701, seed])
            .permutation(np.arange(16**3) % 16)
            .reshape((16,) * 3)
        )
    if task == "bits":
        return labels(table(permutation("identity")), "left")
    return labels(operation(16, task), "left")


def full_interaction(scores):
    out = np.asarray(scores, dtype=np.float64)
    for ax in range(scores.ndim - 1):
        out = out - out.mean(ax, keepdims=True)
    return out


def disallowed(observed, mask, q):
    """The classes on the same lines are forbidden by the Latin property."""
    y = np.zeros(mask.shape + (q,), bool)
    y[mask] = np.eye(q, dtype=bool)[observed]
    out = np.zeros_like(y)
    for ax in range(mask.ndim):
        out |= y.any(ax, keepdims=True)
    return out


def diagnostics(scores, truth, mask, is_latin):
    q = len(truth)
    scores = scores.astype(np.float64)
    target = target_from_labels(truth, q, np.float64)
    high = full_interaction(scores)
    low = scores - high
    denied = disallowed(truth[mask], mask, q)
    count = (~denied).sum(-1)
    raw = scores.argmax(-1)
    predicted = np.take_along_axis(denied, raw[..., None], axis=-1)[..., 0]
    impossible = np.take_along_axis(denied, truth[..., None], axis=-1)[..., 0]
    if is_latin:
        assert not impossible[~mask].any()
    uniform = np.where(count, (~impossible) / np.maximum(1, count), 1 / q)
    valid = np.where(denied & (count[..., None] > 0), -np.inf, scores)
    # Counts are known from the observed labels only. This linear baseline issues
    # a score proportional to the negative of the number of occurrences on lines.
    reduced = target * mask[..., None]
    counts = -sum(reduced.sum(axis=ax, keepdims=True) for ax in range(mask.ndim))
    result = dict(
        excluded_guess=predicted[~mask].mean(),
        excluded_uniform=denied[~mask].mean(),
        excluded_true=impossible[~mask].mean(),
        empty_choice=np.mean(count[~mask] == 0),
        uniform_remaining=uniform[~mask].mean(),
        allowed_acc=(valid.argmax(-1) == truth)[~mask].mean(),
    )
    # Fractional tie credit for the count baseline.
    ties = counts == counts.max(axis=-1, keepdims=True)
    chosen = np.take_along_axis(ties, truth[..., None], axis=-1)[..., 0]
    result["count_acc"] = (chosen / ties.sum(-1))[~mask].mean()
    for name, out in (("net", scores), ("high", high), ("low", low)):
        for split, m in (("train", mask), ("test", ~mask)):
            f, y = out[m], target[m]
            fields = dict(
                acc=(f.argmax(-1) == truth[m]).mean(),
                corr=(f * y).sum() / (y * y).sum(),
                sqerr=((f - y) ** 2).sum() / (y * y).sum(),
                power=(f * f).sum() / (y * y).sum(),
            )
            if split == "test":
                fields["inverse_acc"] = (f.argmin(-1) == truth[m]).mean()
            result.update({name + "_" + split + "_" + k: v for k, v in fields.items()})
    if is_latin:
        p = mask.mean()
        assert abs(result["low_train_corr"] * p + result["low_test_corr"] * (1 - p)) < 1e-10
        assert result["allowed_acc"] >= result["net_test_acc"]
    return result


def single(task, seed, objective, rate):
    cfg = TableConfig(
        task, "left", "relu", 256, seed, 0.25, 600, rate=rate, objective=objective
    )
    y = task_labels(task, seed)
    mask = train_mask(cfg, len(y))
    assert latin(y) == (task != "random")
    record, _, w = train(cfg, values=y, keep_weights=True)
    scores = MODELS[cfg.model].forward(w)[0]
    a, b, c, _ = w
    stats = diagnostics(scores, y, mask, task != "random")
    assert stats["net_train_acc"] == record["train_acc"]
    assert stats["net_test_acc"] == record["test_acc"]
    yield dict(
        first_perfect=record["first_perfect"],
        dead=((a.max(0) + b.max(0) + c.max(0)) <= 0).sum(),
        **stats,
    )


def settings():
    for (objective, rate), seed, task in product(REGIMES, range(7100, 7108), TASKS):
        yield dict(task=task, seed=seed, objective=objective, rate=rate)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["objective"], r["rate"]].append(r)
    for (name, obj, rate), g in groups.items():
        assert len(g) == 8
        values = {
            k: np.array([float(r[k]) for r in g])
            for k in g[0]
            if k not in ("task", "seed", "objective", "rate", "first_perfect")
        }
        assert all(np.isfinite(v).all() for v in values.values())
        gain = values["high_test_acc"] - values["net_test_acc"]
        yield dict(
            task=name,
            objective=obj,
            rate=rate,
            n=len(g),
            positive_low=int((values["low_train_corr"] > 0).sum()),
            below_chance=int((values["net_test_acc"] < 1 / 16).sum()),
            high_wins=int((gain > 0).sum()),
            high_gain=mean(gain),
            **{k: mean(v) for k, v in values.items()},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        rows = read_panel(FILE)
        check_keys(rows, list(settings()), 1)
    else:
        rows = run_panel(FILE, settings(), single, 1, args.resume)
    save(list(summarize(rows)), "below_chance_summary.csv")
