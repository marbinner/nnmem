"""Stream fixed-size groups of numerical results and check keys before resuming."""

import csv
from itertools import islice
from .shrinking import OUT


def read_panel(filename):
    with (OUT / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def check_keys(rows, settings, size, allow_prefix=False):
    if len(rows) % size:
        raise ValueError("Incomplete group in existing results")
    if len(rows) > size * len(settings) or (
        not allow_prefix and len(rows) != size * len(settings)
    ):
        raise ValueError("Unexpected number of rows")
    for i, row in enumerate(rows):
        if not all(row.get(k) == str(v) for k, v in settings[i // size].items()):
            raise ValueError(f"Different setting at row {i}")
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"Incomplete row {i}")


def run_panel(filename, settings, run, rows_per_setting, resume=False, interval=1):
    """Every setting is a dictionary whose keys are saved alongside the outcomes."""
    settings = list(settings)
    path = OUT / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = read_panel(filename) if resume and path.exists() else []
    check_keys(prev, settings, rows_per_setting, allow_prefix=True)
    start = len(prev) // rows_per_setting
    keys = list(prev[0]) if prev else None
    with path.open("a" if prev else "w", newline="") as f:
        writer = None
        for n, settings_i in enumerate(islice(settings, start, None), start + 1):
            rows = list(run(**settings_i))
            if len(rows) != rows_per_setting:
                raise ValueError((settings_i, len(rows)))
            batch = []
            for row in rows:
                if row.keys() & settings_i.keys():
                    raise ValueError("Outcome name shadows setting")
                r = {**settings_i, **row}
                if keys is None:
                    keys = list(r)
                if set(keys) != r.keys():
                    raise ValueError("Different outcome keys")
                batch.append(r)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
                if not prev:
                    writer.writeheader()
            writer.writerows(batch)
            f.flush()
            if n % interval == 0 or n == len(settings):
                print(filename, n, "/", len(settings), flush=True)
    rows = read_panel(filename)
    check_keys(rows, settings, rows_per_setting)
    return rows
