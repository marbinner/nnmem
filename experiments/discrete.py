"""Step the original four-neuron network by simultaneous gradient descent."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from .shrinking import SEEDS, conditions, quartet, save


def requests():
    for j in (6, 10, 14):
        delta = 2.**-j
        for seed in SEEDS:
            p, q = quartet(seed, 4)
            for family, param, bias in conditions(4, delta):
                if family == 'power' and param != .75:
                    continue
                for flip in (0, 1):
                    for tree in (1, 0):
                        yield (dict(j=j, seed=seed, family=family, parameter=param,
                                    problem='AB'[flip], summation='tree' if tree else 'serial'),
                               (delta, bias, p[0], q[0], flip, tree, 0., .1, 6_000_000))


def calculate(pairs, workers=3):
    src = Path(__file__).with_name('pair_gd.cpp')
    with TemporaryDirectory() as d:
        exe = Path(d)/'step'
        subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-O3',
                        '-ffp-contract=off', str(src), '-o', str(exe)], check=True)

        def work(chunk):
            payload = '\n'.join(' '.join(map(str, args)) for _, args in chunk)+'\n'
            result = subprocess.run([str(exe)], input=payload, check=True,
                                    text=True, capture_output=True).stdout.splitlines()
            rows = []
            for (row, args), answer in zip(chunk, result, strict=True):
                steps, side, final = answer.split()
                rows.append(dict(**row, rate=args[7], cap=args[8], steps=int(steps),
                                 max_side=side, final_mse=final))
            return rows

        n = 4
        with ThreadPoolExecutor(max_workers=workers) as pool:
            chunks = [pairs[i:i+n] for i in range(0, len(pairs), n)]
            return [row for batch in pool.map(work, chunks) for row in batch]


if __name__ == '__main__':
    rows = calculate(list(requests()))
    save(rows, 'shrinking_gd.csv')
    print(sum(r['steps'] < 0 for r in rows), 'runs did not reach the threshold.')
