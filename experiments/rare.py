"""Study 06c. Model diagnostics and readout changes with no held-out answers."""

import argparse
import csv
from itertools import product

import numpy as np

from .shrinking import OUT, save
from .table_fit import TableConfig, train, train_mask, truth, target_from_labels

LAMBDA = 0.1
METHODS = ("original", "drop", "ordinary", "observed", "whole", "missing", "joint", "clip")


def design(w):
    a, b, c, d = w.astype(np.float64)
    q, h = a.shape
    f = (a[:, None, None, :] * b[None, :, None, :] * c[None, None, :, :]).reshape(q**3, h)
    gram = (a.T @ a) * (b.T @ b) * (c.T @ c)
    return f, d.T, gram


def alternatives(w, mask, train_labels, penalty=LAMBDA):
    """Use only observed labels and the known Cartesian input domain."""
    f, original, gram = design(w)
    mask = mask.ravel()
    s = f[mask]
    q = w.shape[1]
    p = mask.mean()
    gs = s.T @ s
    gu = gram - gs
    obs = np.diag(gs)
    total = np.diag(gram)
    vis = np.divide(obs, total, out=np.zeros_like(obs), where=total > 0.0)
    B = {
        "ordinary": np.eye(len(total)) * np.diag(gu).mean(),
        "observed": np.diag(obs) * (1 - p) / p,
        "whole": np.diag(total) * (1 - p),
        "missing": np.diag(np.diag(gu)),
        "joint": gu,
    }
    energy = total * np.sum(original**2, axis=1)
    scarce = vis < p / 2
    diagnostics = dict(
        low=int(sum(scarce)),
        visibility_min=min(vis),
        visibility_median=np.median(vis),
        largest_term_visibility=vis[np.argmax(energy)],
        low_energy_frac=energy[scarce].sum() / energy.sum() if energy.sum() else 0.0,
    )
    y = target_from_labels(train_labels, q, np.float64)
    rhs = s.T @ y
    scores = f @ original
    outputs = {"original": scores, "drop": f[:, ~scarce] @ original[~scarce]}
    for name, matrix in B.items():
        # Minimum-norm solve also handles a redundant or all-zero feature.
        coeff = np.linalg.lstsq(gs + penalty * matrix, rhs, rcond=None)[0]
        outputs[name] = f @ coeff
    length = np.linalg.norm(scores, axis=1, keepdims=True)
    outputs["clip"] = scores / np.maximum(1.0, length / np.sqrt(1 - 1 / q))
    assert np.linalg.norm(outputs["joint"][~mask]) <= (1 + 1e-8) * np.linalg.norm(y) / (
        2 * np.sqrt(penalty)
    )
    return outputs, diagnostics


def metrics(scores, mask, labels):
    mask = mask.ravel()
    labels = labels.ravel()
    q = scores.shape[-1]
    err = np.sum((scores - target_from_labels(labels, q, float)) ** 2, axis=1) / (1 - 1 / q)
    pred = scores.argmax(-1)
    missing = err[~mask]
    top = np.sort(missing)[-int(np.ceil(0.01 * len(missing))) :]
    return dict(
        train_error=err[mask].mean(),
        test_error=missing.mean(),
        train_acc=np.mean(pred[mask] == labels[mask]),
        test_acc=np.mean(pred[~mask] == labels[~mask]),
        top_percent_error_share=top.sum() / missing.sum() if missing.sum() else 0.0,
        largest_error=max(missing),
        median_error=np.median(missing),
    )


def settings():
    for seed, w, name in product(range(6160, 6176), (64, 256), ("half", "quarter", "mixed")):
        yield TableConfig(name, "right", "product", w, seed, 0.25, 600)


def run_one(cfg):
    record, _, w = train(cfg, keep_weights=True)
    y = truth(cfg)
    mask = train_mask(cfg, len(y))
    outputs, diagnostics = alternatives(w, mask, y[mask])
    for method, score in outputs.items():
        out = metrics(score, mask, y)
        if method == "original":
            np.testing.assert_allclose(
                out["test_error"], record["test_error"], rtol=1e-4, atol=1e-8
            )
        yield dict(
            seed=cfg.seed,
            width=cfg.width,
            task=cfg.task,
            method=method,
            **diagnostics,
            **out,
            changed_predictions=int(
                np.sum(score.argmax(-1) != outputs["original"].argmax(-1))
            ),
        )


def aggregate(data):
    for task, width in product(("half", "quarter", "mixed"), (64, 256)):

        def group(name):
            ans = [
                r
                for r in data
                if r["task"] == task and int(r["width"]) == width and r["method"] == name
            ]
            assert [int(r["seed"]) for r in ans] == list(range(6160, 6176))
            return {
                k: np.array([float(r[k]) for r in ans])
                for k in ans[0]
                if k not in ("task", "method")
            }

        raw = group("original")
        for name in METHODS:
            x = group(name)
            diff = x["test_acc"] - raw["test_acc"]
            ratio = raw["test_error"] / x["test_error"]
            out = dict(
                task=task,
                width=width,
                method=name,
                count=len(diff),
                median_error_ratio=np.median(ratio),
                mean_acc_change=np.mean(diff),
                accuracy_wins=int(sum(diff > 0)),
                accuracy_losses=int(sum(diff < 0)),
                error_wins=int(sum(ratio > 1)),
                error_losses=int(sum(ratio < 1)),
            )
            for k in (
                "train_error",
                "test_error",
                "train_acc",
                "test_acc",
                "low",
                "top_percent_error_share",
                "low_energy_frac",
                "largest_term_visibility",
                "median_error",
            ):
                out["mean_" + k] = np.mean(x[k])
                out["median_" + k] = np.median(x[k])
            yield out


def run(resume):
    path = OUT / "rare.csv"
    skip = 0
    if resume:
        with path.open() as f:
            prev = list(csv.DictReader(f))
        if len(prev) % len(METHODS):
            raise ValueError("Partial record")
        skip = len(prev) // len(METHODS)
    with path.open("a" if resume else "w", newline="") as f:
        writer = None
        for idx, cfg in enumerate(settings()):
            if idx < skip:
                row = prev[idx * len(METHODS)]
                assert (int(row["seed"]), int(row["width"]), row["task"]) == (
                    cfg.seed,
                    cfg.width,
                    cfg.task,
                )
                continue
            rows = list(run_one(cfg))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                if not skip:
                    writer.writeheader()
            writer.writerows(rows)
            f.flush()
            if (idx + 1) % 6 == 0:
                print(idx + 1, flush=True)
    with path.open() as f:
        data = list(csv.DictReader(f))
    save(list(aggregate(data)), "rare_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args().resume)
