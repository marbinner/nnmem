"""Exhaustive small cases for the one-parameter gradient code in Study 00b."""
from pathlib import Path
from math import sqrt
import csv
import numpy as np


def enumerate_labels(k):
    indices = np.arange(2**k, dtype=np.int64)
    return 2 * ((indices[:, None] >> np.arange(k)) & 1) - 1


def check(k):
    # Keep the integer code and the numerical gradient computation separate.
    x = 2.**np.arange(k)
    x /= np.linalg.norm(x)
    y = enumerate_labels(k)
    gradient = (0. * x - y) @ x
    weight = -gradient  # eta = 1
    gaps = np.diff(np.sort(weight))
    mse = ((weight[:, None] * x - y)**2).mean()
    return dict(bits=k, label_vectors=len(y), distinct_weights=len(np.unique(weight)),
                predicted_radius=sqrt(3 / (4**k - 1)), observed_radius=gaps.min()/2,
                predicted_mse=1 - 1/k, observed_mse=mse)


if __name__ == "__main__":
    rows = [check(k) for k in range(1, 13)]
    out = Path(__file__).resolve().parent / "results" / "scalar_code.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Checked {sum(r['label_vectors'] for r in rows):,} label vectors.")
