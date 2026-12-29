"""Study 01. Solve two-example regression, then train in feature space to check it."""
import csv
from math import ceil, log, log1p
from pathlib import Path

import numpy as np

TARGET = .05
COSINES = (0., .25, .5, .75, .8, .9, .95, .99, 1.)
RATES = (.05, .2, .5, .9)
OUT = Path(__file__).resolve().parent / "results" / "exact_pairs.csv"


def sample(seed, rho, sign):
    """Random rotation of two unit inputs, with labels drawn from one fair bit."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-u[1], u[0]])
    x = np.vstack((u, rho * u + np.sqrt(1 - rho**2) * v))
    y = rng.choice([-1., 1.]) * np.array([1., sign])
    return x, y


def features(x, degree):
    if degree == 1:
        return x
    if degree == 2:
        return np.einsum("ij,ik->ijk", x, x).reshape(len(x), -1)
    raise ValueError("Use degree 1 or 2")


def predict(rho, sign, degree, rate):
    """Exact first crossing of TARGET in real arithmetic. None means impossible."""
    eigenvalue = 1 + sign * rho**degree
    if eigenvalue == 0:
        return None
    step = rate * eigenvalue
    if step == 1:
        return 1
    log_factor = log1p(-step) if step < 1 else log(step - 1)
    return ceil(log(TARGET) / (2 * log_factor))


def train(phi, y, rate, budget=5000):
    """Explicit weight updates. No access to the analytic prediction."""
    w = np.zeros(phi.shape[1])
    for t in range(budget + 1):
        error = phi @ w - y
        if (error @ error) / len(y) <= TARGET:
            return t
        if t < budget:
            w -= rate * (phi.T @ error)
    return None


def sweep(seeds=range(8)):
    for rho in COSINES:
        for sign in (1, -1):
            for seed in seeds:
                x, y = sample(seed, rho, sign)
                for degree in (1, 2):
                    phi = features(x, degree)
                    for rate in RATES:
                        expected = predict(rho, sign, degree, rate)
                        actual = train(phi, y, rate)
                        yield dict(seed=seed, cosine=rho, relation=sign, degree=degree,
                                   rate=rate, predicted_steps=expected, measured_steps=actual)


if __name__ == "__main__":
    rows = list(sweep())
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    finite = sum(row["predicted_steps"] is not None for row in rows)
    mismatches = sum(row["predicted_steps"] != row["measured_steps"] for row in rows)
    print(f"{finite} finite predictions, {len(rows) - finite} impossible cases, {mismatches} discrepancies")
