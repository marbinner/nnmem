"""Summarize study 08, keeping graph masks as units of replication."""

from collections import defaultdict
from itertools import product
from math import sqrt
from statistics import mean, stdev
import csv

from .composition import OPERATIONS, SIZES, DENSITIES, STEPS, prediction
from .shrinking import OUT, save


def grouped(path, keys):
    groups = defaultdict(list)
    with (OUT / path).open() as file:
        for row in csv.DictReader(file):
            row = {
                k: (v if k == "base" else float(v) if "." in v or "e" in v else int(v))
                for k, v in row.items()
            }
            groups[tuple(row[k] for k in keys)].append(row)
    return groups


def graph_summary():
    keys = ("m", "c", "base")
    g = grouped("composition_graph.csv", keys)
    assert set(g) == set(product(SIZES, DENSITIES, OPERATIONS))
    for (m, c, base), rows in g.items():
        assert [r["seed"] for r in rows] == list(range(8100, 8116))
        h, acc = prediction(base, c)
        for r in rows:
            assert r["bits"] + r["components"] == m * m
            assert 0 <= r["bits"] <= r["observed"]
            assert 0 <= r["known_unseen"] <= m**3 - r["observed"]
            assert abs(h - r["limit_information"]) < 1e-10
            assert abs(acc - r["limit_accuracy"]) < 1e-10
            assert abs(r["information"] - r["bits"] / m**2) < 1e-12
            assert (
                abs(
                    r["accuracy_contribution"]
                    - 0.5
                    - 0.5 * r["known_unseen"] / (m**3 * (1 - c / m))
                )
                < 1e-12
            )
            r["largest_fraction"] = r["largest"] / (m * m)
        result = dict(
            m=m, c=c, base=base, masks=len(rows), limit_information=h, limit_accuracy=acc
        )
        for k in (
            "information",
            "accuracy_contribution",
            "accuracy_fixed_mask",
            "largest_fraction",
        ):
            values = [r[k] for r in rows]
            result[k] = mean(values)
            result["se_" + k] = stdev(values) / sqrt(len(rows))
        yield result


def learning_summary():
    keys = ("m", "c", "base", "step")
    g = grouped("composition_learning.csv", keys)
    assert set(g) == set(product((8, 16), (0.5, 1.0, 2.0), OPERATIONS, STEPS))
    for key, rows in g.items():
        assert [r["seed"] for r in rows] == list(range(8200, 8204))
        assert all(r["starts"] == 256 for r in rows)
        assert all(0.5 <= r["pred_test"] <= r["optimal_test"] + 1e-10 for r in rows)
        out = dict(zip(keys, key))
        out.update(masks=len(rows), starts_per_mask=rows[0]["starts"])
        for k in (
            "pred_test",
            "mean_test",
            "optimal_test",
            "pred_train",
            "mean_train",
            "unseen_with_overlap",
        ):
            out[k] = mean(r[k] for r in rows)
        for split in ("train", "test"):
            differences = [r["mean_" + split] - r["pred_" + split] for r in rows]
            out["avg_difference_" + split] = mean(differences)
            out["avg_absolute_difference_" + split] = mean(map(abs, differences))
        yield out


if __name__ == "__main__":
    save(list(graph_summary()), "composition_graph_summary.csv")
    learn = list(learning_summary())
    save(learn, "composition_learning_summary.csv")
    for key in learn[0]:
        if "difference" in key:
            print(key, mean(r[key] for r in learn))
