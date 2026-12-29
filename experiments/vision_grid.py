"""Study 04. Paired image memorization with hidden development and confirmation partitions."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product

import numpy as np

from .panels import check_keys, read_panel, run_panel
from .shrinking import save

TRANSFORMS = ("original", "random", "maxcut", "mincut")
ARCH = {
    "mlp": ("relu_1_bias", "gelu_1_bias", "relu_3_bias", "tanh_1_no"),
    "cnn": ("cnn_bn", "cnn"),
}
OPT = (("adam", 0.001), ("momentum", 0.02))
METRICS = ("loss_epoch", "perfect_epoch", "p90_epoch")


def settings(panel, split):
    if split == "dev":
        data = ("fashion", "mnist")
        seeds = range(26, 32)
    elif split == "confirm":
        data = ("fashion", "mnist", "cifar")
        seeds = range(10000, 10016)
    else:
        raise ValueError(split)
    if split == "dev":
        indices = product(seeds, ARCH[panel], data)
    else:
        # Keep one dataset resident at a time.
        indices = ((s, a, d) for d, s, a in product(data, seeds, ARCH[panel]))
    for seed, arch, dataset in indices:
        for obj, (opt, lr), prep, transform in product(
            ("bce", "ce"), OPT, ("raw", "center"), TRANSFORMS
        ):
            yield dict(
                dataset=dataset,
                seed=seed,
                arch=arch,
                optimizer=opt,
                lr=lr,
                batch_size=64,
                max_epochs=120,
                width=128,
                objective=obj,
                target=0.1,
                n=256,
                precision="float32",
                preprocessing=prep,
                transform=transform,
                mode="inputs" if obj == "ce" else "joint",
            )


def run_one(split, **setting):
    from .sign_vision import Setup, single

    args = setting.copy()
    meta = {k: args.pop(k) for k in ("dataset", "seed", "transform", "preprocessing", "mode")}
    full = single(cfg=Setup(**args), split=split, **meta)
    assert setting.items() <= full.items()
    yield {k: v for k, v in full.items() if k not in setting}


def summary(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = tuple(
            r[k] for k in ("dataset", "arch", "optimizer", "objective", "preprocessing")
        )
        seed = int(r["seed"])
        batch = groups[key].setdefault(seed, {})
        assert r["transform"] not in batch
        batch[r["transform"]] = r
        if np.isfinite(float(r["last_loss"])):
            assert int(r["total_updates"]) == int(r["last_epoch"]) * 4
            assert float(r["last_accuracy"]) <= 1
            assert all(int(r[k]) >= 0 or int(r[k]) == -1 for k in METRICS)
    for key, paired in groups.items():
        for batch in paired.values():
            assert set(batch) == set(TRANSFORMS)
        limits = {int(r["max_epochs"]) for group in paired.values() for r in group.values()}
        if len(limits) != 1:
            raise ValueError("Paired runs need one common epoch cap")
        censored = limits.pop() + 1
        for metric in METRICS:

            def times(method):
                hits = np.array([int(x[method][metric]) for x in paired.values()])
                return np.where(hits == -1, censored, hits)

            for a, b in (
                ("original", "random"),
                ("original", "maxcut"),
                ("original", "mincut"),
                ("random", "maxcut"),
            ):
                before, after = times(a), times(b)
                yield dict(
                    dataset=key[0],
                    arch=key[1],
                    optimizer=key[2],
                    objective=key[3],
                    preprocessing=key[4],
                    metric=metric,
                    a=a,
                    b=b,
                    seeds=len(paired),
                    no_hit_a=int((before == censored).sum()),
                    no_hit_b=int((after == censored).sum()),
                    nonfinite_a=sum(
                        not np.isfinite(float(x[a]["last_loss"])) for x in paired.values()
                    ),
                    nonfinite_b=sum(
                        not np.isfinite(float(x[b]["last_loss"])) for x in paired.values()
                    ),
                    wins_b=int((before > after).sum()),
                    ties=int((before == after).sum()),
                    wins_a=int((before < after).sum()),
                    median_a=np.median(before),
                    median_b=np.median(after),
                    median_paired_ratio=np.median(before / after),
                    mean_update_saving=np.mean(4 * (before - after)),
                )


def panel_run(panel, split, resume=False, summarize=False, fashion_only=False):
    name = f"vision_{split}_{panel}"
    cfg = list(settings(panel, split))
    if fashion_only:
        if (panel, split) != ("cnn", "confirm"):
            raise ValueError("This subset is for the convolutional confirmation only")
        name += "_fashion"
        cfg = [r for r in cfg if r["dataset"] == "fashion"]
    if summarize:
        if fashion_only:
            rows = read_panel("vision_confirm_cnn.csv")
            check_keys(rows, list(settings(panel, split)), 1, allow_prefix=True)
            rows = [r for r in rows if r["dataset"] == "fashion"]
        else:
            rows = read_panel(name + ".csv")
        check_keys(rows, cfg, 1)
    else:
        from functools import partial
        import torch

        torch.set_num_threads(1)
        rows = run_panel(
            name + ".csv", cfg, partial(run_one, split), 1, resume=resume, interval=16
        )
    save(list(summary(rows)), name + "_summary.csv")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("panel", choices=ARCH)
    parser.add_argument("split", choices=("dev", "confirm"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--fashion-only", action="store_true")
    panel_run(**vars(parser.parse_args()))
