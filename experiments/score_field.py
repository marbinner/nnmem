"""Export one synthetic unseen-only example for the interactive algebra page.

The first predetermined seed of 07c is used. Training rows are omitted.
"""

from math import isclose

import numpy as np

from .operations import answers, rename
from .panels import read_panel
from .shrinking import save
from .table_fit import TableConfig, train_mask, train
from .unseen import Constraints


def sample():
    seed = 7200
    task = "bits"
    cfg = TableConfig(task, "left", "relu", 256, seed, 0.25, 600, rate=0.005, objective="ce")
    y = rename(answers(task, seed), seed)
    mask = train_mask(cfg, 16)
    store = {}
    train(cfg, values=y, checkpoints=(600,), observer=store.__setitem__)
    raw = store[600][~mask].astype(np.float64)
    raw -= raw.mean(-1, keepdims=True)
    projected = Constraints(mask).residual(raw)[~mask]
    original = next(
        r
        for r in read_panel("unseen.csv")
        if int(r["seed"]) == seed and r["task"] == task and int(r["step"]) == 600
    )
    for name, pred in (("raw", raw), ("residual", projected)):
        count = np.sum(pred.argmax(-1) == y[~mask])
        assert isclose(count / len(raw), float(original[name + "_acc"]), abs_tol=1e-12)
        print(name, int(count), len(raw))
    for (i, j, k), a, x, b in zip(np.argwhere(~mask), y[~mask], raw, projected, strict=True):
        yield dict(
            i=i,
            j=j,
            k=k,
            answer=a,
            raw_pick=x.argmax(),
            residual_pick=b.argmax(),
            **{f"class{j}": float(f"{v:.9g}") for j, v in enumerate(x)},
        )


if __name__ == "__main__":
    save(list(sample()), "score_field.csv")
