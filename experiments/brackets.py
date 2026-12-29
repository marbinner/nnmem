"""Study 06b. Run the fixed comparison and save every hit time and checkpoint."""

import argparse
import csv
from dataclasses import replace
from itertools import product

from .algebra import FAMILIES
from .table_fit import TableConfig, MODELS, train, measure, train_mask, truth
from .shrinking import OUT


def runs(panel):
    if panel == "primary":
        seeds = range(6100, 6112)
        tasks = ("mixed",)
        methods = (
            ("product", 64, 0.025),
            ("product", 256, 0.025),
            ("treeL", 32, 0.025),
            ("treeR", 32, 0.025),
        )
    elif panel == "operators":
        seeds = range(6120, 6128)
        tasks = FAMILIES
        methods = (("product", 64, 0.025),)
    elif panel == "mlp":
        seeds = range(6140, 6148)
        tasks = ("mixed",)
        methods = (("relu", 256, 0.025), ("relu", 256, 0.005), ("cubic", 256, 0.025))
    else:
        raise ValueError(panel)
    for seed, task, (model, width, rate), fraction, order in product(
        seeds, tasks, methods, (0.25, 0.5, 1.0), ("left", "right")
    ):
        yield TableConfig(task, order, model, width, seed, fraction, 600, rate=rate)


def single(cfg):
    report, trajectory, w = train(cfg, keep_weights=True)
    out = MODELS[cfg.model].forward(w)[0]
    y = truth(cfg)
    fixed = ~train_mask(replace(cfg, fraction=0.5), len(y))
    err, acc = measure(out, y, fixed)
    report.update(
        second_half_error=err,
        second_half_acc=acc,
        full_acc=(out.argmax(-1) == y).mean(),
        dead=None,
    )
    if cfg.model == "relu":
        a, b, c, _ = w
        # A hidden unit is inactive on the whole cube iff its largest possible sum is <=0.
        report["dead"] = int(((a.max(0) + b.max(0) + c.max(0)) <= 0).sum())
    return report, trajectory


def run_panel(panel, resume=False):
    path = OUT / f"brackets_{panel}.csv"
    hist = OUT / f"brackets_{panel}_history.csv"
    OUT.mkdir(exist_ok=True)
    if resume:
        with path.open() as f:
            reports = list(csv.DictReader(f))
        with hist.open() as f:
            events = list(csv.DictReader(f))
        # Resume only on a consistent prefix of the same protocol.
        if len(events) != 9 * len(reports):
            raise ValueError("Inconsistent checkpoint files")
    else:
        reports = []
    with (
        path.open("a" if resume else "w", newline="") as f,
        hist.open("a" if resume else "w", newline="") as g,
    ):
        output = checkpoints = None
        for index, cfg in enumerate(runs(panel)):
            if index < len(reports):
                if not all(str(v) == reports[index][k] for k, v in vars(cfg).items()):
                    raise ValueError("Inconsistent configuration")
                continue
            report, trajectory = single(cfg)
            record = dict(index=index, **report)
            if output is None:
                output = csv.DictWriter(f, fieldnames=record, lineterminator="\n")
                checkpoints = csv.DictWriter(
                    g, fieldnames=["index", *trajectory[0]], lineterminator="\n"
                )
                if not reports:
                    output.writeheader()
                    checkpoints.writeheader()
            output.writerow(record)
            checkpoints.writerows(dict(index=index, **r) for r in trajectory)
            f.flush()
            g.flush()
            if (index + 1) % 12 == 0:
                print(panel, index + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("primary", "operators", "mlp"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_panel(args.panel, args.resume)
