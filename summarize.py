"""Summarize the pilot and create the accompanying scientific figure."""
import csv
from collections import defaultdict
from pilot import OUT, WIDTH, SIMILARITIES, NOISE_LEVELS, DIGIT_WIDTHS

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BLUE = '#1265a8'
RED = '#c34b23'
INK = '#182f43'


def read_results():
    data = defaultdict(dict)
    with (OUT / 'runs.csv').open() as file:
        for r in csv.DictReader(file):
            group = r["experiment"], r["labels"], float(r["level"]), int(r["width"])
            obs, pred = int(r['mse_steps']), int(r['linearized_steps'])
            data[group][int(r['seed'])] = {
                'steps': obs, 'perfect': int(r['perfect_steps']), 'predicted': pred,
                'error_pct': 100 * abs(pred - obs) / obs,
            }
            if r['test_parity_accuracy_at_mse']:
                data[group][int(r['seed'])]['test_pct'] = 100 * float(r['test_parity_accuracy_at_mse'])
    with (OUT / 'matched_digits.csv').open() as file:
        for r in csv.DictReader(file):
            group = 'matched', r['labels'], r['matching'], WIDTH
            data[group][int(r['seed'])] = dict(epochs=int(r['bce_epochs']),
                perfect=int(r['perfect_epochs']), cosine=float(r['mean_cosine']))
    with (OUT / 'summary.csv').open('w', newline='') as file:
        out = csv.writer(file)
        out.writerow(['experiment', 'labels', 'level_or_match', 'width', 'metric',
                      'runs', 'q25', 'median', 'q75'])
        for group, rows in data.items():
            expected = range(20, 40) if group[0] == 'matched' else range(20)
            assert set(rows) == set(expected)
            for name in rows[min(rows)]:
                vals = [row[name] for row in rows.values()]
                out.writerow([*group, name, len(vals), *np.percentile(vals, [25, 50, 75]).round(5)])
    return data


def summarize_omission():
    """Average first within seeds. Resample entire seeds for paired uncertainty."""
    groups = defaultdict(dict)
    with (OUT / 'omission.csv').open() as file:
        for r in csv.DictReader(file):
            key = r['matching'], r['labels']
            probe = (int(r['seed']), int(r['training_position']))
            groups[key][probe] = (float(r['full_margin']) > 0, float(r['omitted_margin']) > 0)
    rng = np.random.default_rng(7000)
    indices = rng.integers(0, 20, size=(10000, 20))
    with (OUT / 'omission_summary.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['match', 'labels', 'included_pct', 'omitted_pct', 'drop_pp', 'p2.5', 'p97.5'])
        differences = {}
        for key, v in groups.items():
            assert v.keys() == groups['random', 'agree'].keys()
            assert all(sum(s == k for s, _ in v) == 8 for k in range(20, 40))
            acc = np.array([v[k] for k in sorted(v)]).reshape(20, 8, 2).mean(axis=1) * 100
            drop = acc[:, 0] - acc[:, 1]
            differences[key] = drop
            interval = np.percentile(drop[indices].mean(axis=1), [2.5, 97.5])
            writer.writerow([*key, *acc.mean(axis=0), drop.mean(), *interval])
        d = differences
        effect = ((d['similar', 'oppose'] - d['similar', 'agree'])
                  - (d['random', 'oppose'] - d['random', 'agree']))
        interval = np.percentile(effect[indices].mean(axis=1), [2.5, 97.5])
        writer.writerow(['interaction', '', '', '', effect.mean(), *interval])


def draw(data):
    def chart(ax, title, ticks, xlabel, ylabel, series, metric, log=False):
        ax.set_title(title, loc='left', fontsize=13, pad=15, weight='bold')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#deE6ea', lw=.9)
        ax.spines[['right', 'top', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#c3d0da')
        ax.tick_params(axis='both', which='both', length=0, pad=7)
        ax.set_xlabel(xlabel, labelpad=8)
        ax.set_ylabel(ylabel, labelpad=9)
        if log:
            ax.set_yscale('log')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f'{n:g}'))
        axis = np.arange(len(ticks))
        ax.set_xticks(axis, ticks)
        for (label, keys), color, marker in zip(series, (BLUE, RED), ('o', 's')):
            values = np.array([[row[metric] for row in data[k].values()] for k in keys])
            q1, med, q3 = np.percentile(values, [25, 50, 75], axis=1)
            ax.fill_between(axis, q1, q3, color=color, alpha=.14, lw=0)
            ax.plot(axis, med, color=color, marker=marker, label=label, lw=2.3, ms=6)
        ax.legend(loc='best', frameon=False, fontsize=10, handlelength=1.6)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.subplots_adjust(left=.092, bottom=.125, right=.965, top=.84, wspace=.29, hspace=.63)
    fig.text(.043, .94, 'When is a random label easy to fit?', fontsize=21, weight='bold')
    fig.text(.043, .898, 'One hidden ReLU layer  /  20 runs per condition  /  Lines show medians and shading shows the middle 50%.',
             fontsize=11, color='#42586a')
    digit_labels = [('True parity', 'parity'), ('Shuffled parity', 'shuffled')]
    pair_labels = [('Same labels', 'agree'), ('Opposite labels', 'oppose')]
    chart(axes[0, 0], 'A   Replacing digits with noise', ['0', '0.25', '0.5', '0.75', '1'],
          'Noise mixing parameter', 'Steps to MSE ≤ 0.05',
          [(s, [('digits', y, l, WIDTH) for l in NOISE_LEVELS]) for s, y in digit_labels], 'steps')
    chart(axes[0, 1], 'B   Moving synthetic pairs closer', ['0', '0.5', '0.9', '0.99'],
          'Pair cosine similarity (discrete settings)', 'Steps to MSE ≤ 0.05  ·  log scale',
          [(s, [('pairs', y, l, WIDTH) for l in SIMILARITIES]) for s, y in pair_labels], 'steps', True)
    chart(axes[1, 0], 'C   Pairing real digit images', ['Random pairs', 'Similar pairs'],
          'How the 128 images were paired', 'Epochs to cross-entropy ≤ 0.1',
          [(s, [('matched', y, l, WIDTH) for l in ('random', 'similar')]) for s, y in pair_labels], 'epochs')
    chart(axes[1, 1], 'D   Predicting fit time from initialization', [str(m) for m in DIGIT_WIDTHS],
          'Hidden units', 'Absolute prediction error (%)',
          [(s, [('digits', y, 0., m) for m in DIGIT_WIDTHS]) for s, y in digit_labels], 'error_pct')
    for ax in (axes[0, 0], axes[1, 1]):
        ax.set_ylim(bottom=0)
    fig.text(.043, .032, 'A, B and D use full-batch gradient descent. C uses minibatch SGD and a separate set of seeds. All panels except D use 256 hidden units.',
             fontsize=9.5, color='#42586a')
    fig.savefig(OUT / 'memorization.png', dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK})
    draw(read_results())
    summarize_omission()
