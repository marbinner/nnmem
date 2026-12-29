"""Export a small, self-contained public data file for the static explorer."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import re
from statistics import median, mean

import algebra_site

BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'


def findings():
    records = []
    for line in (BASE / 'README.md').read_text().splitlines():
        if not re.match(r'^\| F\d+ \|', line):
            continue
        ident, link, text = (v.strip() for v in line.strip('|').split('|'))
        kind, path = re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)', link).groups()
        assert path.startswith(('studies/', 'PILOT.md'))
        assert (BASE / path.split('#')[0]).is_file()
        records.append([ident, kind, path, text.replace('**','').replace('$','')])
    assert len(records) == len({record[0] for record in records}) > 0
    return records


def small_gap():
    """Data for the shrinking-bias and local stability views."""
    ratios, stability = defaultdict(list), defaultdict(list)
    with (RESULTS / 'shrinking_summary.csv').open() as file:
        for r in csv.DictReader(file):
            if r['family'] == 'power':
                ratios[r['parameter']].append([int(r['j']), float(r['ratio']), float(r['frozen'])])
    with (RESULTS / 'transverse_gd.csv').open() as file:
        paired = defaultdict(list)
        for r in csv.DictReader(file):
            paired[r['method'], r['multiplier'], int(r['j'])].append(
                (float(r['max_side']) > .01, int(r['steps']) < 0))
    for (method, rate, j), values in sorted(paired.items()):
        assert len(values) == 24
        stability[method + rate].append([j, *map(sum, zip(*values))])
    return ratios, stability


def product_times():
    groups = {}
    with (RESULTS / 'product_gd.csv').open() as file:
        for r in csv.DictReader(file):
            j = int(r['j'])
            times = [int(r[k]) for k in ('steps_A', 'steps_B', 'mean_A', 'mean_B')]
            assert groups.setdefault(j, times) == times
    with (RESULTS / 'product_flow.csv').open() as file:
        for r in csv.DictReader(file):
            j = int(r['j'])
            if j in groups:
                groups[j].extend(float(r[k]) for k in ('time_A', 'time_B', 'mean_A', 'mean_B'))
    return [[j, *values] for j, values in sorted(groups.items())]


def brackets():
    from experiments.algebra import permutation, spectrum
    cases = []
    with (RESULTS / 'brackets_exact.csv').open() as file:
        for r in csv.DictReader(file):
            if r['order'] != 'right':
                continue
            p = permutation(r['task'])
            m = spectrum(p, 'right')
            assert int((m != 0).sum()) == int(r['rank'])
            cases.append(dict(name=r['task'].title(), p=p.tolist(),
                              matrix=(4*m).astype(int).tolist(),
                              rank=int(r['rank']), code=int(r['sufficient_class_width'])))
    return cases


def table_transfer():
    grouped = defaultdict(list)
    with (RESULTS / 'brackets_primary.csv').open() as file:
        runs = {r['index']: r for r in csv.DictReader(file)}
    with (RESULTS / 'brackets_primary_history.csv').open() as file:
        for row in csv.DictReader(file):
            run = runs[row['index']]
            model = run['width'] if run['model'] == 'product' else run['model']
            key = run['order'] + run['fraction'] + model
            grouped[key, int(row['step'])].append([float(row[k]) if row[k] else None
                                               for k in ('train_acc','test_acc','train_error','test_error')])
    curves = defaultdict(list)
    for (key, t), points in sorted(grouped.items()):
        assert len(points)==12
        curves[key].append([t, *(round(mean(x),8) if x[0] is not None else None
                                   for x in zip(*points))])
    return curves


def composition():
    graph, learning = defaultdict(list), defaultdict(list)
    with (RESULTS / 'composition_graph_summary.csv').open() as file:
        for r in csv.DictReader(file):
            assert int(r['masks']) == 16
            cols = ('c', 'accuracy_contribution', 'information', 'largest_fraction',
                    'limit_accuracy', 'limit_information')
            graph[r['base']+r['m']].append([round(float(r[col]),7) for col in cols])
    with (RESULTS / 'composition_learning_summary.csv').open() as file:
        for r in csv.DictReader(file):
            assert int(r['masks']) == 4 and int(r['starts_per_mask']) == 256
            cols = ('step', 'pred_test', 'mean_test', 'optimal_test', 'pred_train', 'mean_train')
            key = r['base']+r['m']+'-'+str(int(2*float(r['c'])))
            learning[key].append([round(float(r[col]),7) for col in cols])
    for group in (graph, learning):
        assert len(group) == 36
        for curve in group.values():
            assert len(curve) == 10 and curve == sorted(curve)
    return graph, learning


def words():
    data = defaultdict(list)
    with (RESULTS / 'word_transfer.csv').open() as file:
        for row in csv.DictReader(file):
            series = data[row['order']+row['mode']]
            assert int(row['seed']) == 9100 + len(series)
            series.append([float(row[k]) for k in ('pair_acc', 'test_acc', 'length_4',
                                                    'length_5', 'length_6', 'length_7')])
    assert len(data) == 6
    for key, series in data.items():
        assert len(series) == 64
        data[key] = [[round(x,7) for x in r] for r in [[*map(mean, zip(*series))], *series]]
    return data


def build():
    groups = defaultdict(list)
    with (RESULTS / 'symmetry.csv').open() as file:
        for r in csv.DictReader(file):
            groups[r['model'], float(r['cosine'])].append(
                (int(r['original_steps']), int(r['flipped_steps'])))
    flips = {}
    for (model, rho), pairs in groups.items():
        assert len(pairs) == 21
        a, b = zip(*pairs)
        flips.setdefault(model, []).append(
            [rho, median(a), median(b), round(median(x/y for x, y in pairs), 4),
             sum(x > y for x, y in pairs)])
    for values in flips.values():
        values.sort()
    digits = defaultdict(dict)
    with (RESULTS / 'summary.csv').open() as file:
        for r in csv.DictReader(file):
            if r['experiment'] == 'digits':
                assert int(r['runs']) == 20
                key = (r['labels'], int(r['width']), float(r['level_or_match']))
                digits[key][r['metric']] = float(r['median'])
    widths, noise = {}, {}
    for (labels, width, level), m in sorted(digits.items()):
        if level == 0:
            widths.setdefault(labels, []).append([width, m['steps'], m['predicted'], m['error_pct']])
        if width == 256:
            noise.setdefault(labels, []).append([level, m['steps'], m['test_pct'], m['perfect']])
    gaps, stability = small_gap()
    graph, learning = composition()
    data = dict(flips=flips, widths=widths, noise=noise, gaps=gaps, stability=stability,
                products=product_times(), brackets=brackets(), transfer=table_transfer(),
                graph=graph, learning=learning, words=words(), findings=findings())
    return '// Generated by build_site.py from public results and the README.\nconst research = ' + \
        json.dumps(data, ensure_ascii=False, indent=2) + ';\n'


if __name__ == '__main__':
    (BASE / 'docs' / 'data.js').write_text(build())
    algebra_site.write()
