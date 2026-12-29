"""Label-independent signing interventions and a small CPU training harness."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .vision_data import subset


def centered(x):
    return x - x.mean(axis=0, keepdims=True)


def unit(x):
    norms = np.linalg.norm(x.reshape(len(x), -1), axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("Cannot normalize a zero image")
    return x / norms.reshape(-1, *(1,) * (x.ndim - 1))


def gram(x):
    x = unit(x).reshape(len(x), -1)
    return np.clip(x @ x.T, -1.0, 1.0)


def parity_parts(G):
    """Infinite-width bias-free two-layer ReLU NTK with trainable layers."""
    odd = 0.5 * G
    even = (np.sqrt(1 - G**2) / 2 + G * np.arcsin(G)) / np.pi
    return odd, even


def sign_cut(G, start, seed, direction=-1, sweeps=8):
    """Coordinate updates to reduce (-1) or increase (+1) squared NTK overlap."""
    odd, even = parity_parts(G)
    C = odd * even
    np.fill_diagonal(C, 0)
    rng = np.random.default_rng([702, seed])
    s = start.copy()
    for _ in range(sweeps):
        changes = 0
        for j in rng.permutation(len(s)):
            if direction * s[j] * (C[j] @ s) < 0:
                s[j] *= -1
                changes += 1
        if changes == 0:
            break
    return s


def signed(x, y, signs, mode="joint"):
    # Image sign flip in the coordinates as presented to the learner.
    if mode not in ("joint", "inputs", "labels"):
        raise ValueError(mode)
    if mode != "labels":
        x = x * signs.reshape(-1, *(1,) * (x.ndim - 1))
    if mode != "inputs":
        y = y * signs
    return x, y


def prepare(x, y, seed, transform, preprocessing, mode="joint"):
    if preprocessing == "center":
        x = centered(x)
    elif preprocessing != "raw":
        raise ValueError(preprocessing)
    if transform == "original":
        s = np.ones(len(x))
    else:
        s = np.random.default_rng([701, seed]).choice([-1.0, 1.0], len(x))
        if transform in ("mincut", "maxcut"):
            s = sign_cut(gram(x), s, seed, direction=1 if transform == "mincut" else -1)
        elif transform != "random":
            raise ValueError(transform)
    x, y = signed(x, y, s, mode)
    x = unit(x) * sqrt(np.prod(x.shape[1:]))
    return x, y


def model(name, shape, outputs, width=128):
    if name.startswith("cnn"):
        bn = name == "cnn_bn"
        layers = []
        inch = shape[0]
        for out in (12, 24):
            layers.append(nn.Conv2d(inch, out, 3, padding=1, bias=not bn))
            if bn:
                layers.append(nn.BatchNorm2d(out))
            layers.extend([nn.ReLU(), nn.MaxPool2d(2)])
            inch = out
        layers.extend(
            [
                nn.Flatten(),
                nn.Linear(24 * (shape[-1] // 4) ** 2, width),
                nn.ReLU(),
                nn.Linear(width, outputs),
            ]
        )
        return nn.Sequential(*layers)
    act, depth, bias = name.split("_")
    activation = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "leaky": nn.LeakyReLU,
    }[act]
    layers = [nn.Flatten()]
    inch = int(np.prod(shape))
    for i in range(int(depth)):
        layers.extend((nn.Linear(inch, width, bias=bias == "bias"), activation()))
        inch = width
    layers.append(nn.Linear(inch, outputs, bias=bias == "bias"))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class Setup:
    arch: str = "relu_1_bias"
    optimizer: str = "adam"
    lr: float = 0.001
    batch_size: int = 64
    max_epochs: int = 200
    width: int = 128
    objective: str = "bce"
    target: float = 0.1
    n: int = 256
    precision: str = "float32"


def get_images(seed, dataset, n, split, objective):
    if (split == "dev" and seed >= 1000) or (
        split == "confirm" and not 10000 <= seed < 20000
    ):
        raise ValueError("Seed outside the designated split")
    x, _ = subset(dataset, split, seed, n)
    rng = np.random.default_rng([703, seed])
    y = rng.choice([-1.0, 1.0], n) if objective != "ce" else rng.integers(0, 10, size=n)
    return x, y


def train(x, y, seed, cfg):
    if len(x) != len(y) or cfg.n != len(x):
        raise ValueError("Expected exactly n samples")
    multi = cfg.objective == "ce"
    dtype = getattr(torch, cfg.precision)
    inputs = torch.tensor(x, dtype=dtype)
    target = torch.tensor(y, dtype=torch.long if multi else dtype)
    torch.manual_seed(71000 + seed)
    generator = torch.Generator().manual_seed(72000 + seed)
    net = model(cfg.arch, x.shape[1:], 10 if multi else 1, cfg.width).to(dtype=dtype)
    if cfg.optimizer == "adam":
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    elif cfg.optimizer in ("sgd", "momentum"):
        opt = torch.optim.SGD(
            net.parameters(), lr=cfg.lr, momentum=0.9 if cfg.optimizer == "momentum" else 0.0
        )
    else:
        raise ValueError("unknown optimizer")

    def loss_fn(pred, target):
        if multi:
            return F.cross_entropy(pred, target)
        if cfg.objective == "bce":
            return F.binary_cross_entropy_with_logits(pred.flatten(), target * 0.5 + 0.5)
        if cfg.objective == "mse":
            return F.mse_loss(pred.flatten(), target)
        raise ValueError("unknown objective")

    first_all = first_loss = first_90 = -1
    final_loss, acc = np.inf, 0.0
    updates = 0
    for epoch in range(cfg.max_epochs + 1):
        # Evaluate the same full training set at each epoch, with frozen running stats.
        net.eval()
        with torch.no_grad():
            pred = net(inputs)
            final_loss = loss_fn(pred, target).item()
            correct = pred.argmax(dim=1) == target if multi else pred.flatten() * target > 0
            count = int(correct.sum())
            acc = count / cfg.n
            if first_all < 0 and count == cfg.n:
                first_all = epoch
            if first_loss < 0 and final_loss <= cfg.target:
                first_loss = epoch
            if first_90 < 0 and acc >= 0.9:
                first_90 = epoch
        if (
            (first_all >= 0 and first_loss >= 0)
            or epoch == cfg.max_epochs
            or not np.isfinite(final_loss)
        ):
            break
        net.train()
        for idx in torch.randperm(cfg.n, generator=generator).split(cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(inputs[idx]), target[idx])
            loss.backward()
            opt.step()
            updates += 1
    return dict(
        loss_epoch=first_loss,
        perfect_epoch=first_all,
        p90_epoch=first_90,
        last_epoch=epoch,
        last_loss=round(final_loss, 8),
        last_accuracy=acc,
        total_updates=updates,
    )


def single(seed, dataset, cfg, transform, preprocessing="raw", mode="joint", split="dev"):
    if cfg.objective == "ce" and mode != "inputs":
        raise ValueError("Only input-only signs for ten classes")
    x, y = get_images(seed, dataset, cfg.n, split, cfg.objective)
    xp, yp = prepare(x, y, seed, transform, preprocessing, mode)
    result = train(xp, yp, seed, cfg)
    return dict(
        dataset=dataset,
        seed=seed,
        **vars(cfg),
        preprocessing=preprocessing,
        transform=transform,
        mode=mode,
        **result,
    )
