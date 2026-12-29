"""Study 02. Paired sign intervention with independent labels and shared starts."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

from pilot import init, LR, TARGET, MAX_STEPS
import numpy as np

WIDTH = 128
COSINES = (0., .9, .99)
SEEDS = range(100, 121)
MODELS = ("tanh", "relu", "shifted_tanh")


def datasets(seed, rho):
    rng = np.random.default_rng(8000 + seed)
    q, r = np.linalg.qr(rng.standard_normal((64, 64)))
    u, v = (q * np.sign(r.diagonal())).T.reshape(2, 32, 64)
    x = np.vstack([u, rho * u + np.sqrt(1 - rho**2) * v])
    y = rng.choice([-1., 1.], size=64)
    d = np.repeat([1., -1.], 32)
    return (x, y), (x * d[:, None], y * d)


def evaluate(x, y, w, a, model):
    z = x @ w
    if model == 'relu':
        h, deriv = np.maximum(z, 0.), z > 0.
    elif model in ('tanh', 'shifted_tanh'):
        h = np.tanh(z + (.5 if model == 'shifted_tanh' else 0.))
        deriv = 1. - h**2
    else:
        raise ValueError(model)
    scale = 1 / np.sqrt(len(a))
    error = (h @ a) * scale - y
    gw = (x.T @ (deriv * (error[:, None] * a))) * scale
    ga = (h.T @ error) * scale
    return error @ error / len(y), gw, ga


def fit(seed, data, model):
    w, a = init(seed, 64, WIDTH)
    for step in range(MAX_STEPS + 1):
        loss, gw, ga = evaluate(*data, w, a, model)
        if loss <= TARGET:
            return step, w, a
        if step < MAX_STEPS:
            w -= LR * gw
            a -= LR * ga
    return None, w, a


def run(seed):
    rows = []
    for rho in COSINES:
        first, second = datasets(seed, rho)
        for model in MODELS:
            ta, wa, aa = fit(seed, first, model)
            tb, wb, ab = fit(seed, second, model)
            gap = max(np.max(abs(wa - wb)), np.max(abs(aa - ab)))
            rows.append(dict(seed=seed, cosine=rho, model=model, original_steps=ta,
                             flipped_steps=tb, final_max_weight_difference=gap))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for batch in pool.map(run, SEEDS) for r in batch]
    out = Path(__file__).resolve().parent / 'results' / 'symmetry.csv'
    out.parent.mkdir(exist_ok=True)
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for rho in COSINES:
        for model in MODELS:
            group = [r for r in rows if r['cosine'] == rho and r['model'] == model]
            times = np.array([[r['original_steps'], r['flipped_steps']] for r in group], float)
            print(rho, model, 'medians', np.median(times, axis=0), 'ratio',
                  np.median(times[:,0]/times[:,1]), 'faster', sum(times[:,0]>times[:,1]),
                  'timeouts', np.isnan(times).sum())
