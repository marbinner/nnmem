"""Follow-up on real images with minibatch SGD, binary cross-entropy and iid weights."""
from pilot import OUT, WIDTH, balanced, digits, load_digits
from concurrent.futures import ProcessPoolExecutor
import csv

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

BATCH = 32
RATE = 4.0       # on the mean batch loss
BCE_TARGET = .1
MAX_EPOCHS = 2000


def labelings(x, seed):
    """Hold X fixed. Match two random halves of X, then assign balanced random bits."""
    rng = np.random.default_rng(4000 + seed)
    n = len(x) // 2
    similarities = x[:n] @ x[n:].T
    left, right = linear_sum_assignment(similarities, maximize=True)
    bits = balanced(rng, n)
    for name, partner in [('random', rng.permutation(n)), ('similar', right)]:
        cos = np.mean(similarities[left, partner])
        for labels, sign in [('agree', 1), ('oppose', -1)]:
            y = np.empty(len(x))
            y[left] = bits
            y[n + partner] = sign * bits
            yield name, labels, cos, y


def fit(x, y, seed):
    rng = np.random.default_rng(5000 + seed)
    w = rng.standard_normal((x.shape[1], WIDTH))
    a = rng.standard_normal(WIDTH)
    scale = WIDTH**-0.5
    eta = RATE * scale / BATCH
    perfect = hit = None
    for epoch in range(MAX_EPOCHS + 1):
        margins = y * (np.maximum(x @ w, 0.) @ a) * scale
        if hit is None and np.logaddexp(0., -margins).mean() <= BCE_TARGET:
            hit = epoch
        if perfect is None and np.all(margins > 0.):
            perfect = epoch
        if (hit is not None and perfect is not None) or epoch == MAX_EPOCHS:
            break
        for ids in rng.permutation(len(x)).reshape(-1, BATCH):
            xm, ym = x[ids], y[ids]
            h = np.maximum(xm @ w, 0.)
            error = -ym * expit(-ym * (h @ a) * scale)
            w -= eta * (xm.T @ ((h > 0.) * (error[:, None] * a)))
            a -= eta * (h.T @ error)
    return hit, perfect


def run(seed):
    _, _, _, x, _, _ = next(digits(seed, *load_digits(return_X_y=True)))
    rows = []
    for matching, labels, cosine, y in labelings(x, seed):
        hit, perfect = fit(x, y, seed)
        rows.append(dict(seed=seed, matching=matching, labels=labels,
                         mean_cosine=cosine, bce_epochs=hit, perfect_epochs=perfect))
    return rows


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(run, range(20, 40)) for row in batch]
    with (OUT / 'matched_digits.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} follow-up runs to {OUT / 'matched_digits.csv'}")
