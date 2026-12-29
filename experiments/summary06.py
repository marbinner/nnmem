"""Validate all runs in a study 06 panel, then aggregate training and test metrics."""

from collections import defaultdict
import argparse
import csv

import numpy as np

from .algebra import spectrum, permutation, best_error
from .brackets import runs
from .shrinking import OUT, save


def read(panel, history=False):
    filename = f"brackets_{panel}{'_history' if history else ''}.csv"
    with (OUT / filename).open() as f:
        return list(csv.DictReader(f))


def validate(panel):
    rows = read(panel)
    checkpoints = read(panel, history=True)
    assert len(checkpoints) == 9 * len(rows)
    for idx, (cfg, r) in enumerate(zip(runs(panel), rows, strict=True)):
        assert int(r["index"]) == idx
        assert all(str(v) == r[k] for k, v in vars(cfg).items())
        assert int(r["n_train"]) == int(16**3 * cfg.fraction)
        trace = checkpoints[9 * idx : 9 * idx + 9]
        assert [int(s["step"]) for s in trace] == [0, 1, 10, 25, 50, 100, 200, 500, 600]
        assert all(int(s["index"]) == idx for s in trace)
        assert all(v == r[k] for k, v in trace[-1].items())
        n = int(r["n_train"])
        assert bool(r["test_acc"]) == (n < 4096)
        if n < 4096:
            assert (
                abs(
                    n * float(r["train_acc"])
                    + (4096 - n) * float(r["test_acc"])
                    - 4096 * float(r["full_acc"])
                )
                < 1e-7
            )
        if cfg.fraction == 0.5:
            assert r["second_half_acc"] == r["test_acc"]
        if cfg.fraction == 1.0:
            assert r["train_acc"] == r["full_acc"]
            lower = 0.0
            if cfg.model in ("product", "cubic"):
                lower = best_error(spectrum(permutation(cfg.task), cfg.order), cfg.width)
            if cfg.model == "treeL" and cfg.order == "right":
                lower = best_error(spectrum(permutation(cfg.task), cfg.order), 16)
            assert all(float(s["train_error"]) >= lower - 1e-6 for s in trace)
    return rows


def summary(panel):
    data = validate(panel)
    keys = ("task", "order", "model", "width", "fraction", "rate")
    groups = defaultdict(list)
    for r in data:
        groups[tuple(r[k] for k in keys)].append(r)
    output = []
    for key, group in groups.items():
        r = dict(zip(keys, key))
        r.update(n=len(group))
        for metric in ["first_error", "first_perfect"]:
            hits = [int(s[metric]) for s in group if int(s[metric]) >= 0]
            r[metric + "_hits"] = len(hits)
            r[metric + "_median_hit"] = np.median(hits) if hits else None
        for metric in [
            "train_error",
            "train_acc",
            "test_error",
            "test_acc",
            "full_acc",
            "second_half_acc",
            "dead",
        ]:
            m = [float(s[metric]) for s in group if s[metric]]
            r[metric] = np.mean(m) if m else None
            if metric in ["test_acc", "test_error"]:
                r[metric + "_median"] = np.median(m) if m else None
                r[metric + "_min"] = min(m) if m else None
                r[metric + "_max"] = max(m) if m else None
        output.append(r)
    return output


def comparisons():
    data = validate("primary")
    d = {
        (r["seed"], r["order"], r["model"], int(r["width"]), float(r["fraction"])): r
        for r in data
    }

    def value(seed, model, width, order, fraction, metric="test_acc"):
        return float(d[str(seed), order, model, width, fraction][metric])

    for seed in range(6100, 6112):
        left = value(seed, "product", 256, "left", 0.5)
        right = value(seed, "product", 256, "right", 0.5)
        w64 = value(seed, "product", 64, "right", 0.25)
        w256 = value(seed, "product", 256, "right", 0.25)
        ltree = value(seed, "treeL", 32, "right", 0.25)
        rtree = value(seed, "treeR", 32, "right", 0.25)
        yield dict(
            seed=seed,
            half_L256=left,
            half_R256=right,
            primary2=left - right,
            quarter_R64=w64,
            quarter_R256=w256,
            quarter_gap=w64 - w256,
            quarter_treeL_on_R=ltree,
            quarter_treeR_on_R=rtree,
            quarter_tree_gap=rtree - ltree,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("primary", "operators", "mlp"))
    args = parser.parse_args()
    save(summary(args.panel), f"brackets_{args.panel}_summary.csv")
    if args.panel == "primary":
        save(list(comparisons()), "brackets_paired.csv")
