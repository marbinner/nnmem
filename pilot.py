"""A controlled test of memorization speed. See PILOT.md for the design."""
import csv
from pathlib import Path
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from sklearn.datasets import load_digits

SEEDS = range(20)
WIDTH = 256
DIGIT_WIDTHS = (64, WIDTH, 1024, 4096)
LR = 0.05                 # on half the SUM of squared errors
MAX_STEPS = 5000
TARGET = 0.05             # MSE on signed {-1,+1} targets, starting at 1
SIMILARITIES = (0., .5, .9, .99)
NOISE_LEVELS = (0., .25, .5, .75, 1.)
OUT = Path(__file__).resolve().parent / "results"


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def balanced(rng, n):
    return rng.permutation(np.tile([-1., 1.], n // 2))


def paired(seed):
    """Each pair has cosine rho. All inputs from distinct pairs are orthogonal."""
    rng = np.random.default_rng(1000 + seed)
    q, r = np.linalg.qr(rng.normal(size=(64, 64)))
    u, v = (q * np.sign(r.diagonal())).T.reshape(2, 32, 64)
    signs = balanced(rng, 32)
    for rho in SIMILARITIES:
        x = np.vstack([u, rho * u + np.sqrt(1. - rho**2) * v])
        for name, multiplier in [('agree', 1), ('oppose', -1)]:
            yield 'pairs', name, rho, x, np.r_[signs, multiplier * signs], None


def digits(seed, data, digits_y):
    """Corrupt the inputs, holding training IDs and label permutations fixed."""
    rng = np.random.default_rng(2000 + seed)
    # Use a random, parity-balanced subset for training. All other digits are held out.
    ids = np.concatenate([rng.choice(np.flatnonzero(digits_y % 2 == i), 64, replace=False)
                          for i in (0, 1)])
    rng.shuffle(ids)
    test = np.setdiff1d(np.arange(len(data)), ids)
    x = unit(data - data[ids].mean(axis=0))
    y = 2. * (digits_y % 2) - 1.
    shuffled = rng.permutation(y[ids])
    noise = unit(rng.standard_normal(x.shape))
    for level in NOISE_LEVELS:
        inputs = unit(np.sqrt(1. - level) * x + np.sqrt(level) * noise)
        held_out = inputs[test], y[test]
        yield 'digits', 'parity', level, inputs[ids], y[ids], held_out
        yield 'digits', 'shuffled', level, inputs[ids], shuffled, held_out


def init(seed, d, width):
    # Opposing copies give exactly zero initial output in real arithmetic.
    rng = np.random.default_rng(3000 + seed)
    half = width // 2
    w = rng.standard_normal((d, half))
    a = rng.standard_normal(half)
    return np.hstack([w, w]), np.r_[a, -a]


def linearized_steps(x, y, w, a):
    """Exact full-batch prediction for the model linearized at initialization."""
    z = x @ w
    h = np.maximum(z, 0.)
    g = (z > 0) * a
    k = (h @ h.T + (x @ x.T) * (g @ g.T)) / len(a)
    values, vectors = np.linalg.eigh(k)
    assert LR * values.max() < 2
    weights = (vectors.T @ y)**2 / len(y)
    rates = (1. - LR * values)**2
    lo, hi = 0, MAX_STEPS + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if weights @ rates**mid <= TARGET:
            hi = mid
        else:
            lo = mid
    return hi if hi <= MAX_STEPS else None


def gd_step(x, h, res, w, a, scale):
    """Update both layers in-place from a single forward pass."""
    grad_a = h.T @ res
    grad_w = x.T @ ((h > 0.) * (res[:, None] * a))
    w -= (LR * scale) * grad_w
    a -= (LR * scale) * grad_a


def train(seed, x, y, held_out, width=WIDTH):
    """Train both layers by simultaneous full-batch gradient descent."""
    w, a = init(seed, x.shape[1], width)
    prediction = linearized_steps(x, y, w, a)
    scale = 1. / np.sqrt(width)
    perfect = None
    hit = None
    test_acc = None
    for step in range(MAX_STEPS + 1):
        h = np.maximum(x @ w, 0.)
        f = (h @ a) * scale
        res = f - y
        if step > 0 and perfect is None and np.all(f * y > 0):
            perfect = step
        if hit is None and np.mean(res**2) <= TARGET:
            hit = step
            if held_out is not None:
                xt, yt = held_out
                test_acc = np.mean((np.maximum(xt @ w, 0.) @ a) * yt > 0)
        if (perfect is not None and hit is not None) or step == MAX_STEPS:
            break
        gd_step(x, h, res, w, a, scale)
    return dict(mse_steps=hit, perfect_steps=perfect, linearized_steps=prediction,
                test_parity_accuracy_at_mse=test_acc)


def run(seed):
    x_digits, y_digits = load_digits(return_X_y=True)
    results = []
    for group, labels, level, x, y, test in [*paired(seed), *digits(seed, x_digits, y_digits)]:
        widths = DIGIT_WIDTHS if group == "digits" and level == 0. else (WIDTH,)
        for width in widths:
            row = dict(seed=seed, experiment=group, labels=labels, level=level, width=width)
            row.update(train(seed, x, y, test, width))
            results.append(row)
    return results


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(run, SEEDS) for row in batch]
    with (OUT / "runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {OUT / 'runs.csv'}")
