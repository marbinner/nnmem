"""Generate the tables for Study 03. All comparisons are paired by construction."""
import csv
from math import sqrt, log
from collections import defaultdict

import numpy as np

from .shrinking import OUT, critical_time, save


def rows(filename):
    with (OUT / filename).open() as f:
        return list(csv.DictReader(f))


def summarize_flow():
    bins = defaultdict(list)
    for r in rows("shrinking_flow.csv"):
        width, j = int(r["width"]), int(r["j"])
        param = float(r["parameter"])
        a, b, la, lb = (float(r[k]) for k in ("time_A", "time_B", "frozen_A", "frozen_B"))
        delta = 2.**-j
        norm = 2*delta/sqrt(width)
        bins[r["family"], param, j].append(
            (a/b, la/lb, norm*a/log(1/delta), norm*b/log(1/delta), norm*b))
    out = []
    for (family, param, j), data in sorted(bins.items()):
        assert len(data) == 24
        ar = np.array(data)
        actual, frozen, na, nb, crit = np.median(ar, axis=0)
        limit = critical_time(param) if family == 'critical' else np.clip(2*param-1, 0, 1)
        observed = crit if family == 'critical' else nb
        error = max(abs(ar[:,4]/limit - 1)) if family == 'critical' else None
        out.append(dict(family=family, parameter=param, j=j, n=len(data), ratio=actual,
                        min_ratio=min(ar[:,0]), max_ratio=max(ar[:,0]), frozen=frozen,
                        normalized_A=na, normalized_B=observed, limit_B=limit,
                        max_relative_error_B=error))
    return out


def summarize_discrete():
    def key(r):
        return tuple(r[k] for k in ('seed', 'j', 'family', 'parameter'))

    lookup = {key(r):r for r in rows('shrinking_flow.csv') if r['width']=='4'}
    groups = defaultdict(list)
    for r in rows('shrinking_gd.csv'):
        ref = float(lookup[key(r)]['time_'+r['problem']])
        time = int(r['steps'])*float(r['rate'])
        groups[int(r['j']), r['problem'], r['summation']].append(
            (time/ref if time>0 else np.nan, float(r['max_side'])))
    out = []
    for (j, problem, order), pairs in sorted(groups.items()):
        assert len(pairs)==32
        ratios, side = np.array(pairs).T
        ok = ratios[np.isfinite(ratios)]
        out.append(dict(j=j, problem=problem, summation=order, n=len(pairs),
                        timeouts=len(pairs)-len(ok), departures=int(sum(side>.01)),
                        max_side=max(side), median_time_over_flow=np.median(ok) if len(ok) else None,
                        max_abs_relative_error=max(abs(ok-1)) if len(ok) else None))
    return out


if __name__ == "__main__":
    save(summarize_flow(), 'shrinking_summary.csv')
    save(summarize_discrete(), 'shrinking_gd_summary.csv')
