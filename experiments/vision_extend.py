"""Follow-up to Study 04. Replay the primary CIFAR comparison for up to 1,200 epochs."""

from argparse import ArgumentParser
from functools import partial

from .panels import check_keys, read_panel, run_panel
from .vision_grid import run_one, settings, summary, METRICS
from .shrinking import save

FILE = "vision_extend.csv"
EPOCHS = 1200


def plan():
    for cfg in settings("mlp", "confirm"):
        if (
            cfg["dataset"],
            cfg["arch"],
            cfg["optimizer"],
            cfg["objective"],
            cfg["preprocessing"],
        ) == ("cifar", "relu_1_bias", "adam", "ce", "raw"):
            yield {**cfg, "max_epochs": EPOCHS}


def check(rows):
    cfg = list(plan())
    check_keys(rows, cfg, 1)
    assert len(rows) == 64
    original = read_panel("vision_confirm_mlp.csv")
    for a, b in zip(cfg, rows, strict=True):
        prev = [
            r
            for r in original
            if all(r[k] == str(v) for k, v in a.items() if k != "max_epochs")
        ]
        assert len(prev) == 1
        for metric in METRICS:
            t = int(b[metric])
            assert -1 <= t <= EPOCHS
            assert int(prev[0][metric]) == (t if t <= 120 else -1)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        rows = read_panel(FILE)
    else:
        import torch

        torch.set_num_threads(1)
        rows = run_panel(FILE, plan(), partial(run_one, "confirm"), 1, args.resume)
    check(rows)
    save(list(summary(rows)), "vision_extend_summary.csv")
