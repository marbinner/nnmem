"""Estimate label dependence by retraining with one training term removed."""
from pilot import OUT, WIDTH, init, gd_step, digits, load_digits
from check_pairs import labelings
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np

STEPS = 300
PROBES = 8


def fit(seed, x, y, omit=None):
    w, a = init(seed, x.shape[1], WIDTH)
    scale = WIDTH**-0.5
    for _ in range(STEPS):
        h = np.maximum(x @ w, 0.)
        res = (h @ a) * scale - y
        if omit is not None:
            # Equivalent to deleting one term from the summed loss.
            res[omit] = 0.
        gd_step(x, h, res, w, a, scale)
    return (np.maximum(x @ w, 0.) @ a) * scale


def run(seed):
    _, _, _, x, _, _ = next(digits(seed, *load_digits(return_X_y=True)))
    probes = np.random.default_rng(6000 + seed).choice(len(x), PROBES, replace=False)
    rows = []
    for matching, labels, _, y in labelings(x, seed):
        full = fit(seed, x, y)
        for i in probes:
            reduced = fit(seed, x, y, i)
            rows.append(dict(seed=seed, matching=matching, labels=labels,
                             training_position=i, full_margin=full[i] * y[i],
                             omitted_margin=reduced[i] * y[i]))
    return rows


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(run, range(20, 40)) for row in batch]
    with (OUT / 'omission.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} paired comparisons to {OUT / 'omission.csv'}")
