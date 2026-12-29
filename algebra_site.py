"""Static tables and unseen logits for the public algebra explorer, with no training rows."""

import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def rows(name):
    with (BASE / "results" / name).open(newline="") as file:
        yield from csv.DictReader(file)


def data():
    widths = [
        [
            int(r[k]) if k != "error_lower" else float(r[k])
            for k in ("k", "plane_minimum_lower", "expanded_sufficient", "error_lower")
        ]
        for r in rows("encoding_width.csv")
        if int(r["k"]) <= 32
    ]
    signals = {e: [] for e in ("two", "three")}
    for r in rows("phase_response.csv"):
        signals[r["encoding"]].append([int(r["k"]), float(r["iid"]), float(r["shared"])])
    assert len(widths) == 32 and len(signals["two"]) == len(signals["three"]) == 15
    scores = {}
    for r in rows("unseen_summary.csv"):
        series = scores.setdefault(r["task"], [])
        series.append(
            [int(r["step"])]
            + [
                round(float(r[k]), 8)
                for k in (
                    "raw_acc",
                    "residual_acc",
                    "projected_acc",
                    "linear_acc",
                    "raw_train_acc",
                )
            ]
        )
    assert len(scores) == 11 and all(len(t) == 8 for t in scores.values())
    field = []
    for r in rows("score_field.csv"):
        i, j, k = map(int, (r["i"], r["j"], r["k"]))
        values = [float(r[f"class{c}"]) for c in range(16)]
        assert values.index(max(values)) == int(r["raw_pick"])
        field.append([256 * i + 16 * j + k, int(r["answer"]), *values])
    assert len(field) == len({r[0] for r in field}) == 3072
    # Expected guesses, the original training logits and the parameters are
    # deliberately absent. The page recomputes the projection from scratch.
    return dict(widths=widths, signals=signals, scores=scores, field=field)


def render():
    content = json.dumps(data(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    content = content.replace("],[", "],\n[")
    return (
        "// Generated from the public tables by algebra_site.py.\nconst algebraData="
        + content
        + ";\n"
    )


def write():
    (BASE / "docs" / "algebra-data.js").write_text(render())


if __name__ == "__main__":
    write()
