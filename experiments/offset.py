"""Study 03c. An additive prediction, individual errors and a no-delay control."""

from itertools import product
from math import log, sqrt
from pathlib import Path
import argparse
import subprocess
import tempfile

import numpy as np
from scipy.special import k0e

from .shrinking import H, quartet, initial_modes, flow, save

WIDTHS = (8, 32, 128)
SEEDS = range(3700, 3708)
EXPONENTS = (8, 12, 16, 20, 24, 28, 32)
GAMMAS = (0.625, 0.875, 1.0, 1.5)


def predict(u, z, delta):
    m = len(u)
    r2 = (z / delta) ** 2
    active = r2 > 0
    delay = np.sinh(u[active]) ** 2 * k0e(r2[active]) / 2
    J = np.sum(r2[active] * np.exp(-2 * delay)) / m
    coeff = 4 * H / ((1 - H) * sqrt(m) * delta)
    return log(coeff / J), log(coeff / np.mean(r2))


def cases(exponents):
    for j, m, seed, gamma, flip in product(exponents, WIDTHS, SEEDS, GAMMAS, (False, True)):
        delta = 2.0**-j
        bias = delta**gamma
        p, q = quartet(seed, m)
        u, z = initial_modes(p, q, delta, bias, flip)
        estimate, base = predict(u, z, delta)
        row = dict(
            j=j,
            width=m,
            seed=seed,
            gamma=gamma,
            problem="AB"[flip],
            estimate=estimate,
            no_delay=base,
        )
        yield row, (p, q, delta, bias, flip), (u, z)


def measured(row, time):
    r = 2 * 2.0 ** (-row["j"]) * time / sqrt(row["width"])
    return dict(
        row,
        time=time,
        normalized=r,
        error=r - row["estimate"],
        base_error=r - row["no_delay"],
    )


def continuous():
    for row, args, _ in cases(EXPONENTS):
        t = flow(*args)[0]
        yield measured(row, t)


def payload(args, modes):
    p, q, delta, bias, flip = args
    u, z = modes
    # In A, z signs coincide after sign removal. In B, u signs are irrelevant.
    keep = [0, 2] if flip else [0, 1]
    values = np.stack((u, z), axis=1).reshape(-1, 4, 2)[:, keep, :]
    return " ".join(map(str, [len(p), delta, *values.ravel()])) + "\n"


def discrete(exponents=EXPONENTS[:3], progress=False):
    src = Path(__file__).with_name("offset_step.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "paired"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-ffp-contract=off",
                str(src),
                "-o",
                str(exe),
            ],
            check=True,
        )
        with subprocess.Popen(
            [str(exe)], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as cmd:
            for row, args, modes in cases(exponents):
                cmd.stdin.write(payload(args, modes))
                cmd.stdin.flush()
                steps = int(cmd.stdout.readline())
                if steps <= 0:
                    raise ArithmeticError(f"Discrete case exceeded cap {row}")
                if progress:
                    print(
                        row["j"],
                        row["width"],
                        row["seed"],
                        row["gamma"],
                        row["problem"],
                        steps,
                        flush=True,
                    )
                yield dict(measured(row, 0.1 * steps), steps=steps)
            cmd.stdin.close()
            if cmd.wait():
                raise RuntimeError("Discrete check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gd", action="store_true")
    args = parser.parse_args()
    if args.gd:
        save(list(discrete(progress=True)), "offset_gd.csv")
    else:
        save(list(continuous()), "offset_flow.csv")
