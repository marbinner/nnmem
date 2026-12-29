"""Study 04c. Change inputs only on step one of a mathematically symmetric pair."""

from argparse import ArgumentParser
from itertools import product

import numpy as np

from .panels import check_keys, run_panel, read_panel
from .shrinking import save

FILE = "first_batch.csv"
STEPS = (0, 1, *range(4, 481, 4))
CASES = (
    ("raw", "float32", "bce"),
    ("center", "float32", "bce"),
    ("raw", "float64", "bce"),
    ("raw", "float32", "margin"),
)


def settings():
    for seed, (pre, precision, form) in product(range(10100, 10116), CASES):
        yield dict(seed=seed, preprocessing=pre, precision=precision, first_loss=form)


def trial(a, b, aa, bb, seed, precision, first_loss, steps=STEPS):
    """Input pairs have matching labels times predictions at initialization."""
    import torch
    from torch.nn import functional as fn
    from .sign_vision import model

    if first_loss not in ("bce", "margin"):
        raise ValueError(first_loss)
    torch.set_num_threads(1)
    dtype = getattr(torch, precision)
    x, y, xp, yp = [torch.as_tensor(t, dtype=dtype) for t in (a, b, aa, bb)]
    paths = []
    for i in range(2):
        torch.manual_seed(71000 + seed)
        learner = model("tanh_1_no", x.shape[1:], 1, 128).to(dtype=dtype)
        opt = torch.optim.SGD(learner.parameters(), lr=0.02, momentum=0.9)
        paths.append((learner, opt))
    gen = torch.Generator().manual_seed(72000 + seed)
    order = iter(())

    def logloss(z, target):
        return torch.logaddexp(torch.zeros_like(z), -z * target).mean()

    def distance(values):
        return max(float(torch.max(torch.abs(v - w))) for v, w in zip(*values, strict=True))

    for step in range(steps[-1] + 1):
        if step in steps:
            vals = {}
            margins = []
            params = []
            buffers = []
            with torch.no_grad():
                for name, (net, opt) in zip(("original", "signed"), paths, strict=True):
                    z = net(x).flatten()
                    margins.append([y * z])
                    vals[name + "_loss"] = float(logloss(z, y))
                    vals[name + "_accuracy"] = float((y * z > 0).sum()) / len(x)
                    params.append(list(net.parameters()))
                    if step:
                        buffers.append([opt.state[p]["momentum_buffer"] for p in params[-1]])
                yield dict(
                    step=step,
                    margin=distance(margins),
                    weight=distance(params),
                    momentum=distance(buffers) if step else 0.0,
                    **vals,
                )
        if step == steps[-1]:
            break
        if step % 4 == 0:
            order = iter(torch.randperm(len(x), generator=gen).split(len(x) // 4))
        idx = next(order)
        for j, (net, opt) in enumerate(paths):
            u, t = (xp, yp) if j == 1 and step == 0 else (x, y)
            opt.zero_grad(set_to_none=True)
            z = net(u[idx]).flatten()
            loss = (
                fn.binary_cross_entropy_with_logits(z, t[idx] * 0.5 + 0.5)
                if step == 0 and first_loss == "bce"
                else logloss(z, t[idx])
            )
            loss.backward()
            opt.step()


def single(seed, preprocessing, precision, first_loss):
    from .sign_vision import get_images, prepare

    x, y = get_images(seed, "cifar", 256, "confirm", "bce")
    a, b = prepare(x, y, seed, "original", preprocessing, "joint")
    aa, bb = prepare(x, y, seed, "random", preprocessing, "joint")
    yield from trial(a, b, aa, bb, seed, precision, first_loss)


def summarize(rows):
    configs = list(settings())
    check_keys(rows, configs, len(STEPS))
    for i, cfg in enumerate(configs):
        group = rows[i * len(STEPS) : (i + 1) * len(STEPS)]
        assert [int(r["step"]) for r in group] == list(STEPS)
        for col in ("margin", "weight", "momentum", "original_loss", "signed_loss"):
            assert np.isfinite([float(r[col]) for r in group]).all()
        record = dict(
            initial=float(group[1]["margin"]),
            first_weight=float(group[1]["weight"]),
            first_momentum=float(group[1]["momentum"]),
            peak=max(float(r["margin"]) for r in group),
            final=float(group[-1]["margin"]),
            crossing_step=next(
                (int(r["step"]) for r in group if float(r["margin"]) > 0.1), -1
            ),
        )
        for tag in ("original", "signed"):
            record[tag + "_epoch"] = next(
                (
                    int(r["step"]) // 4
                    for r in group
                    if int(r["step"]) % 4 == 0 and float(r[tag + "_loss"]) <= 0.1
                ),
                -1,
            )
        yield dict(**cfg, **record)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    a = parser.parse_args()
    rows = (
        read_panel(FILE)
        if a.summarize
        else run_panel(FILE, settings(), single, len(STEPS), a.resume)
    )
    save(list(summarize(rows)), "first_batch_summary.csv")
