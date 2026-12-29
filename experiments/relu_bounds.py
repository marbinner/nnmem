"""Study 10c. Exact sizes, shared initial weights, and both layers trained by GD."""

from argparse import ArgumentParser
from contextlib import contextmanager
from itertools import product
from math import log, sqrt
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .encoding import enc4
from .shrinking import save


def initial_size(k):
    m = 3 * k + 1
    return 16 * m * (12 * k - 1) * (4 + 15 * k * k + k * (9 * k * k + 2)) // 4


def bounds(k):
    m = 3 * k + 1
    s = initial_size(k)
    rate = 1 / (8 * m * s)
    fixed = 0.0
    if 4 * m * s * s < 2**k:
        rate_exponent = 2 * rate * (sqrt(m) / 2 ** (k / 2) + rate * m * (k + 1) ** 2 / 2**k)
        fixed = log(2) / rate_exponent
    return dict(
        k=k,
        width=m,
        initial_size=s,
        step=rate,
        training_mse_target=1 / (16 * m),
        enriched_steps_upper=32 * m * s,
        bare_adaptive_lower=max(0, 2**k - m * s * s),
        bare_fixed_population_lower=fixed,
        bare_flow_time_lower=max(0.0, 2 ** (k / 2) / sqrt(m) - s),
    )


def inputs(words, bare):
    n, k = words.shape
    x = np.array([enc4(g) for g in range(4)])[words].copy()
    x[:, :bare, 2] = 0
    return np.c_[x.reshape(n, -1), np.ones(n)]


def target(words):
    return 1j ** (words.sum(1) % 4)


def representatives(k):
    """For each integer sum, fill symbols starting at the left."""
    return np.clip(np.arange(3 * k + 1)[:, None] - 3 * np.arange(k), 0, 3)


def spline(k, bare=0, choose=()):
    """All positions in front of 'bare' are missing the third sign."""
    if len(choose) != bare or bare > k:
        raise ValueError(bare)
    length = 3 * k - bare
    w = np.zeros((length + 1, 3 * k + 1))
    w[0, -1] = 1
    w[1:, -1] = length / 2 - np.arange(length)
    for j in range(k):
        if j < bare:
            w[1:, 3 * j + choose[j]] = -1
        else:
            w[1:, 3 * j + 1 : 3 * j + 3] = [-1, -0.5]
    v = np.r_[1, 1j - 1, -2 * (1j ** (np.arange(1, length) % 4))]
    factor = np.exp(-1j * np.pi * bare / 4) * 1j ** sum(choose) / 2 ** (bare / 2)
    return w, v * factor


def initialize(k):
    w, v = spline(k)
    scale = sqrt(16 * len(w) * (12 * k - 1))
    return w * scale, v / scale


def forward(x, w, v):
    return np.maximum(x @ w.T, 0) @ v


def step(x, y, w, v, eta):
    """Python reference for simultaneous two-layer gradient descent."""
    h = np.maximum(x @ w.T, 0)
    error = (h @ v - y) / len(x)
    dh = np.real(error[:, None] * v.conj()) * (h > 0)
    return w - eta * (dh.T @ x), v - eta * (error @ h)


@contextmanager
def executable():
    src = Path(__file__).with_name("relu_step.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "step"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-ffp-contract=off",
                str(src),
                "-o",
                str(path),
            ],
            check=True,
        )
        yield path


def fit(path, k, bare, adaptive, cap, stop):
    m = 3 * k + 1
    w0, _ = initialize(k)
    words = representatives(k)
    x = inputs(words, bare)
    y = target(words)
    flag = int(adaptive) if stop else (-1 if adaptive else -2)
    payload = (
        " ".join(
            map(str, [m, flag, cap, initial_size(k), *x.ravel(), *y.view(float), *w0.ravel()])
        )
        + "\n"
    )
    result = subprocess.run(
        [str(path)], input=payload, text=True, capture_output=True, check=True
    )
    vals = np.fromstring(result.stdout, sep=" ")
    steps, hit, elapsed, train = vals[:4]
    w = vals[4 : 4 + m * m].reshape((m, m))
    v = vals[4 + m * m :].view(complex)
    np.testing.assert_allclose(np.mean(abs(forward(x, w, v) - y) ** 2), train, atol=1e-10)
    return (
        w,
        v,
        dict(steps=int(steps), first_target=int(hit), elapsed=elapsed, train_mse=train),
    )


def compare(path, k, adaptive):
    population = np.array(list(product(range(4), repeat=k)))
    target_all = target(population)
    w0, _ = initialize(k)
    steps = 32 * len(w0) * initial_size(k)
    for bare in (0, k):
        w, v, info = fit(path, k, bare, adaptive, steps, bare == 0)
        y = forward(inputs(population, bare), w, v)
        err = abs(y - target_all)
        if not bare:
            assert info["first_target"] > 0 and np.max(err) < 3 / 8
        steps = info["steps"]
        # Strict margin. A tie is not a certified correct class.
        score = target_all.conj() * y
        yield dict(
            k=k,
            adaptive=int(adaptive),
            bare=bare,
            **info,
            population_mse=np.mean(err**2),
            maximum_error=err.max(),
            correct=int(np.sum(score.real > abs(score.imag))),
            total=len(y),
            hidden_motion=np.linalg.norm(w - w0),
            readout_norm=np.linalg.norm(v),
        )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--gd", action="store_true")
    if p.parse_args().gd:
        with executable() as exe:
            rows = []
            for k, adaptive in product(range(1, 6), (True, False)):
                batch = list(compare(exe, k, adaptive))
                print(k, adaptive, batch[0]["steps"], flush=True)
                rows.extend(batch)
            save(rows, "relu_gd.csv")
    else:
        save([bounds(k) for k in range(1, 257)], "relu_bounds.csv")
