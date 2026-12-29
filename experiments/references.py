"""Study 07d. A single-query finite difference and six independent training choices."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from statistics import mean

import numpy as np

from .below_chance import full_interaction
from .operations import answers, rename
from .panels import read_panel, run_panel, check_keys
from .shrinking import save
from .table_fit import TableConfig, target_from_labels, train_mask
from .unseen import Constraints, scores

TASKS = ("bits", "cyclic", "d8_c2", "q8_c2", "mixed_right", "random")
MODELS = ("relu", "biased", "gelu", "deep", "sgd", "attention")
SEEDS = range(7300, 7312)
SIZES = (1, 4, 16, 64)
FILE = "references.csv"


def references(q, seed):
    rng = np.random.default_rng([731, seed])
    iid = rng.integers(q, size=(max(SIZES), 3))
    balanced = np.stack([rng.permutation(q) for _ in range(3)], axis=1)
    return iid, balanced


def difference(f, a):
    """Vectorized evaluation over queries. Each uses its own eight corners only."""
    x = f
    for axis, i in enumerate(a):
        x = x - np.take(x, [i], axis=axis)
    return x


def query(predict, x, anchors):
    """Literal single-query implementation without constructing a grid.

    predict takes one triple and returns its score vector.
    """
    base = predict(tuple(x))
    additions = np.zeros_like(base, dtype=np.float64)
    for a in anchors:
        for mask in range(1, 8):
            point = tuple(a[j] if mask >> j & 1 else x[j] for j in range(3))
            additions += (-1) ** mask.bit_count() * predict(point)
    return base + additions / len(anchors)


def estimates(f, iid, balanced):
    for name, refs in [("iid", iid), ("balanced", balanced)]:
        total = np.zeros_like(f, dtype=np.float64)
        for i, a in enumerate(refs, 1):
            total += difference(f, a)
            if (name == "iid" and i in SIZES) or (name == "balanced" and i == len(refs)):
                yield f"{name}{i}", total / i


def model(name, q=16):
    from torch import nn
    import torch

    if name not in MODELS:
        raise ValueError(name)
    if name == "attention":

        class Classifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.symbol = nn.Embedding(q, 32)
                self.position = nn.Embedding(3, 32)
                self.layer = nn.TransformerEncoderLayer(
                    32, 4, 64, dropout=0, activation="gelu", batch_first=True, norm_first=True
                )
                self.norm = nn.LayerNorm(32)
                self.out = nn.Linear(3 * 32, q)

            def forward(self, inputs):
                tokens = self.symbol(inputs) + self.position(torch.arange(3))
                return self.out(self.norm(self.layer(tokens)).flatten(1))

        return Classifier()
    bias = name != "relu"
    layers = [nn.Linear(q * 3, 256, bias=bias), nn.GELU() if name == "gelu" else nn.ReLU()]
    if name == "deep":
        layers += [nn.Linear(256, 256), nn.ReLU()]
    layers.append(nn.Linear(256, q, bias=bias))
    return nn.Sequential(*layers)


def fit(name, seed, rows, y_train, mask, steps=600):
    import torch
    from torch.nn.functional import cross_entropy, one_hot

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    q = len(mask)
    learner = model(name, q)
    if name == "sgd":
        opt = torch.optim.SGD(learner.parameters(), lr=0.2, momentum=0.9)
    else:
        opt = torch.optim.Adam(learner.parameters(), lr=0.005)
    x = torch.tensor(rows, dtype=torch.long)
    if name != "attention":
        x = one_hot(x, num_classes=q).flatten(1).float()
    train = x[mask.ravel()]
    labels = torch.as_tensor(y_train, dtype=torch.long)
    first = -1
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        y = learner(train)
        loss = cross_entropy(y, labels)
        if first < 0 and (y.argmax(1) == labels).all():
            first = step
        loss.backward()
        opt.step()
    learner.eval()
    with torch.no_grad():
        final = learner(x).to(torch.float64).numpy().reshape(mask.shape + (q,))
    if first < 0 and np.all(final[mask].argmax(1) == y_train):
        first = steps
    if not np.isfinite(final).all():
        raise FloatingPointError((seed, name))
    return first, final


def comparison(logits, mask, y, seed):
    f = logits - logits.mean(-1, keepdims=True)
    con = Constraints(mask)
    target = target_from_labels(y, len(y), np.float64)
    linear = con.complete(target[mask])
    full = full_interaction(f)
    nf = con.residual(f[~mask])
    val = dict(train_acc=scores(f[mask], target[mask])["acc"])
    methods = dict(raw=f, projected=full, residual=nf, linear=linear, scaled=linear + nf / 8)
    for name, arr in methods.items():
        info = scores(arr[~mask], target[~mask])
        for field in ["acc", "error", "alignment"]:
            val[f"{name}_{field}"] = info[field]
    denom = np.sum(full**2)
    val["pf_energy"] = denom / len(y) ** 3
    iid, balanced = references(len(y), seed)
    for name, a in estimates(f, iid, balanced):
        val[name + "_acc"] = scores(a[~mask], target[~mask])["acc"]
        val[name + "_distance"] = np.sum((a - full) ** 2) / denom
    return val


def single(architecture, seed, task):
    cfg = TableConfig(task, "left", "relu", 256, seed, 0.25, 600)
    mask = train_mask(cfg, 16)
    rows = np.indices(mask.shape).reshape(3, -1).T
    y = rename(answers(task, seed), seed)
    first, logits = fit(architecture, seed, rows, y[mask], mask)
    yield dict(first_perfect=first, **comparison(logits, mask, y, seed))


def plan():
    for name, seed, task in product(MODELS, SEEDS, TASKS):
        yield dict(architecture=name, seed=seed, task=task)


def summarize(rows):
    check_keys(rows, list(plan()), 1)
    groups = defaultdict(list)
    for r in rows:
        groups[r["architecture"], r["task"]].append(r)
    for (arch, task), group in groups.items():
        assert [int(r["seed"]) for r in group] == list(SEEDS)
        vals = {
            key: np.array([float(r[key]) for r in group])
            for key in group[0]
            if key not in ("architecture", "task", "seed", "first_perfect")
        }
        assert all(np.isfinite(x).all() for x in vals.values())
        yield dict(
            architecture=arch,
            task=task,
            n=len(group),
            hit_ever=sum(int(r["first_perfect"]) >= 0 for r in group),
            perfect=int((vals["train_acc"] == 1).sum()),
            balanced_wins=int((vals["iid16_distance"] > vals["balanced16_distance"]).sum()),
            **{k: mean(v) for k, v in vals.items()},
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    a = parser.parse_args()
    rows = read_panel(FILE) if a.summarize else run_panel(FILE, plan(), single, 1, a.resume)
    save(list(summarize(rows)), "references_summary.csv")
