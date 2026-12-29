"""Study 07c. Separate line constraints and new signal using only unseen scores."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from statistics import mean

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .operations import TASKS, answers, rename
from .panels import run_panel, read_panel, check_keys
from .shrinking import save
from .table_fit import TableConfig, target_from_labels, train, train_mask
from .below_chance import full_interaction

STEPS = (0, 10, 25, 50, 100, 200, 400, 600)
FILE = "unseen.csv"
METHODS = ("raw", "projected", "only_train", "only_test", "residual", "linear", "combined")


class Constraints:
    """Project scores without forming the full Cartesian-grid matrix."""

    def __init__(self, mask):
        self.mask = np.asarray(mask, bool)
        q = len(mask)
        x = np.argwhere(mask)
        gram = np.ones((len(x), len(x)))
        for ix in x.T:
            gram *= np.equal.outer(ix, ix) - 1 / q
        self.inverse = self.factor = None
        try:
            factor = cho_factor(gram)
            if np.min(abs(np.diag(factor[0]))) > 1e-5:
                self.factor = factor
        except np.linalg.LinAlgError:
            pass
        if self.factor is None:
            self.inverse = np.linalg.pinv(gram, rcond=1e-10, hermitian=True)

    def complete(self, observed):
        """Project observations to a minimum-norm extension with zero line sums."""
        out = np.zeros((*self.mask.shape, observed.shape[-1]))
        if self.factor is not None:
            out[self.mask] = cho_solve(self.factor, observed)
        else:
            out[self.mask] = self.inverse @ observed
        return full_interaction(out)

    def residual(self, unseen):
        """Only the scores on unobserved rows enter this call."""
        out = np.zeros((*self.mask.shape, unseen.shape[-1]))
        out[~self.mask] = unseen
        high = full_interaction(out)
        residual = high - self.complete(high[self.mask])
        assert np.max(abs(residual[self.mask])) < 1e-7
        return residual

    def transforms(self, out, linear):
        """Compute the methods without providing test answers."""
        f = out.astype(np.float64)
        f -= f.mean(-1, keepdims=True)
        s = self.mask
        train = np.zeros_like(f)
        train[s] = f[s]
        test = f - train
        high = full_interaction(f)
        unseen = self.residual(f[~s])
        return dict(
            raw=f,
            projected=high,
            only_train=full_interaction(train),
            only_test=full_interaction(test),
            residual=unseen,
            linear=linear,
            combined=linear + unseen,
        )


def scores(x, y):
    energy = np.sum(y**2)
    corr = np.sum(x * y) / energy
    power = np.sum(x * x) / energy
    best = x.max(-1)
    right = x[np.arange(len(x)), y.argmax(-1)]
    tied = x >= best[:, None] - 1.0e-10
    acc = np.mean((right >= best - 1.0e-10) / tied.sum(-1))
    return dict(acc=acc, error=np.sum((x - y) ** 2) / energy, alignment=corr, power=power)


def metrics(con, y, out):
    s = con.mask
    linear = con.complete(y[s])
    vals = con.transforms(out, linear)
    stats = {}
    for name, pred in vals.items():
        model = scores(pred[~s], y[~s])
        stats.update({name + "_" + k: v for k, v in model.items()})
        if name in ("raw", "projected"):
            fit = scores(pred[s], y[s])
            stats.update({name + "_train_" + k: v for k, v in fit.items()})
    latent = con.residual(y[~s])
    nf = vals["residual"]
    numerator = np.sum(nf * y)
    np.testing.assert_allclose(numerator, np.sum(nf * latent), atol=1.0e-6)
    np.testing.assert_allclose(np.sum(nf * linear), 0, atol=1.0e-6)
    denominator = np.sqrt(np.sum(latent**2) * np.sum(nf**2))
    stats.update(
        residual_cosine=numerator / denominator if denominator > 0 else 0.0,
        residual_target_power=np.sum(latent**2) / np.sum(y[~s] ** 2),
    )
    return stats


def single(seed, task):
    cfg = TableConfig(task, "left", "relu", 256, seed, 0.25, 600, rate=0.005, objective="ce")
    y = rename(answers(task, seed), seed)
    s = train_mask(cfg, len(y))
    con = Constraints(s)
    targets = target_from_labels(y, len(y), np.float64)
    snapshots = {}
    train(cfg, values=y, checkpoints=STEPS, observer=snapshots.__setitem__)
    assert tuple(snapshots) == STEPS
    for k, out in snapshots.items():
        yield dict(step=k, **metrics(con, targets, out))


def settings():
    for seed, task in product(range(7200, 7212), TASKS):
        yield dict(seed=seed, task=task)


def summary(rows):
    by = defaultdict(list)
    for row in rows:
        by[row["task"], int(row["step"])].append(row)
    assert set(by) == set(product(TASKS, STEPS))
    for (task, step), group in by.items():
        assert [int(r["seed"]) for r in group] == list(range(7200, 7212))
        x = {
            k: np.array([float(r[k]) for r in group])
            for k in group[0]
            if k not in ("seed", "step", "task")
        }
        assert all(np.isfinite(v).all() for v in x.values())
        yield dict(
            task=task,
            step=step,
            n=len(group),
            positive=int((x["residual_alignment"] > 0).sum()),
            gain=mean(x["projected_acc"] - x["raw_acc"]),
            residual_wins=int((x["residual_acc"] > x["linear_acc"]).sum()),
            **{k: mean(v) for k, v in x.items()},
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        rows = read_panel(FILE)
        check_keys(rows, list(settings()), len(STEPS))
    else:
        rows = run_panel(FILE, settings(), single, len(STEPS), args.resume)
    save(list(summary(rows)), "unseen_summary.csv")
