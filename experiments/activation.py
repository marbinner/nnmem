"""Study 07e. Switch between smooth and nonsmooth activations at fixed weights."""

from argparse import ArgumentParser
from itertools import product

import numpy as np

from .below_chance import full_interaction
from .operations import answers, rename
from .panels import read_panel, run_panel, check_keys
from .references import model
from .shrinking import save
from .table_fit import TableConfig, target_from_labels, train_mask
from .unseen import Constraints, scores

SCALES = ("gelu", "b4", "b16", "relu")
ARCHITECTURES = (*SCALES, "deep")
STEPS = (0, 25, 50, 100, 200, 600, 1200, 2400, 4800)
SEEDS = range(7400, 7412)
FILE = "activation.csv"


def activate(t, name):
    from torch.nn import functional as fn

    if name == "relu":
        return fn.relu(t)
    if name == "gelu":
        return fn.gelu(t)
    scale = {"b4": 4, "b16": 16}[name]
    return fn.gelu(t * scale) / scale


def forward(net, inputs, name):
    if name == "deep":
        return net(inputs)
    return net[2](activate(net[0](inputs), name))


def evaluate(logits, con, y):
    f = logits - logits.mean(-1, keepdims=True)
    mask = con.mask
    subset = f[mask]
    labels = y[mask].argmax(-1)
    true = subset[np.arange(len(labels)), labels]
    stats = dict(
        train_acc=scores(subset, y[mask])["acc"],
        ce=np.mean(np.logaddexp.reduce(subset - true[:, None], axis=1)),
    )
    for key, a in [
        ("raw", f[~mask]),
        ("projected", full_interaction(f)[~mask]),
        ("residual", con.residual(f[~mask])[~mask]),
    ]:
        result = scores(a, y[~mask])
        for v in ("acc", "power", "alignment"):
            stats[f"{key}_{v}"] = result[v]
    return stats


def snapshots(name, seed, mask, y_train, steps=STEPS):
    """The only target data provided are at training locations."""
    import torch
    from torch.nn.functional import one_hot, cross_entropy

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    q = len(mask)
    net = model("deep" if name == "deep" else "biased", q)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    rows = np.indices(mask.shape).reshape(3, -1).T
    x = one_hot(torch.tensor(rows, dtype=torch.long), num_classes=q).flatten(1).float()
    train = x[mask.ravel()]
    labels = torch.as_tensor(y_train, dtype=torch.long)
    first = -1
    for step in range(steps[-1] + 1):
        opt.zero_grad(set_to_none=True)
        out = forward(net, train, name)
        if first < 0 and (out.argmax(1) == labels).all():
            first = step
        if step in steps:
            with torch.no_grad():
                for variant in ("deep",) if name == "deep" else SCALES:
                    pred = (
                        forward(net, x, variant).double().numpy().reshape(mask.shape + (q,))
                    )
                    if not np.isfinite(pred).all():
                        raise FloatingPointError((name, seed, step, variant))
                    yield step, first, variant, pred
        if step < steps[-1]:
            loss = cross_entropy(out, labels)
            loss.backward()
            opt.step()


def single(seed):
    cfg = TableConfig("bits", "left", "relu", 256, seed, 0.25, 600)
    mask = train_mask(cfg, 16)
    y = rename(answers("bits", seed), seed)
    targets = target_from_labels(y, 16, np.float64)
    con = Constraints(mask)
    for name in ARCHITECTURES:
        for step, first, variant, pred in snapshots(name, seed, mask, y[mask]):
            yield dict(
                trained=name,
                step=step,
                first_perfect=first,
                evaluated=variant,
                **evaluate(pred, con, targets),
            )


def settings():
    return [dict(seed=s) for s in SEEDS]


def conditions():
    for name, step in product(ARCHITECTURES, STEPS):
        for variant in ("deep",) if name == "deep" else SCALES:
            yield dict(trained=name, step=step, evaluated=variant)


def summary(rows):
    cond = list(conditions())
    check_keys(rows, [dict(seed=s, **c) for s, c in product(SEEDS, cond)], 1)
    for i, spec in enumerate(cond):
        group = rows[i :: len(cond)]
        means = {}
        for k in group[0]:
            if k in spec or k in ("seed", "first_perfect"):
                continue
            values = np.array([float(r[k]) for r in group])
            assert np.all(np.isfinite(values))
            means[k] = values.mean()
        yield dict(
            **spec,
            n=len(group),
            perfect=sum(float(r["train_acc"]) == 1 for r in group),
            **means,
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        rows = read_panel(FILE)
    else:
        rows = run_panel(FILE, settings(), single, len(list(conditions())), args.resume)
    save(list(summary(rows)), "activation_summary.csv")
