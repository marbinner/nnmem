"""Study 08. A random operation table, exact conditional entropy and signed gradients."""

from argparse import ArgumentParser
from itertools import product
from math import exp, log2

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .shrinking import save

OPERATIONS = ("cyclic", "dihedral", "permuted", "left", "right", "constant")
SIZES = (8, 16, 32, 64, 128, 256)
DENSITIES = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 3.0)
STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)


def operation(m, name):
    """A known base table. The independently randomized signs are added separately."""
    x, y = np.indices((m, m))
    if name == "cyclic":
        return (x + y) % m
    if name == "dihedral":
        if m % 2:
            raise ValueError(m)
        n = m // 2
        a, r = divmod(x, n)
        b, s = divmod(y, n)
        return (a ^ b) * n + (r + (1 - 2 * a) * s) % n
    if name == "permuted":
        p = np.random.default_rng([801, m]).permutation(m)
        return (x + p[y]) % m
    if name == "left":
        return x
    if name == "right":
        return y
    if name == "constant":
        return np.zeros_like(x)
    raise ValueError(name)


def endpoints(base, indices=None):
    """Map (i,j,k) to the two hidden table positions used in (i*j)*k."""
    m = len(base)
    if indices is None:
        indices = np.arange(m**3)
    first, k = divmod(indices, m)
    second = m * base.ravel()[first] + k
    return first, second


def observed(m, c, seed):
    p = c / m
    rng = np.random.default_rng([802, m, seed, round(c * 100)])
    num = rng.binomial(m**3, p)
    # Conditional on size, every subset has the same probability.
    return rng.choice(m**3, num, replace=False)


def components(base, idx):
    m = len(base)
    u, v = endpoints(base, idx)
    edges = csr_matrix((np.ones(len(u)), (u, v)), shape=(m * m, m * m))
    count, labels = connected_components(edges, directed=False)
    return count, labels.astype(np.int64)


def connected_queries(base, cc):
    """Count all inferable triples in O(m**2 log(m)) space-efficiently.

    For source (i,j) count targets (base[i,j],k) with the same component.
    """
    m = len(base)
    token = np.sort(m * cc + np.arange(m * m) // m)
    wanted = m * cc + base.ravel()
    return int(
        np.sum(
            np.searchsorted(token, wanted, side="right")
            - np.searchsorted(token, wanted, side="left")
        )
    )


def prediction(name, c):
    if name == "constant":
        h = 1 - exp(-c)
        return h, 0.5 * (1 + h)
    if c <= 0.5:
        return c, 0.5
    # Small root of the Poisson(2c) extinction equation.
    q = brentq(lambda x: np.exp(-2 * c * (1 - x)) - x, 0.0, 1 / (2 * c))
    return 1 - q + c * q * q, 0.5 * (1 + (1 - q) ** 2)


def statistics(base, idx):
    n = len(base) ** 2
    k, cc = components(base, idx)
    known = connected_queries(base, cc)
    return dict(
        observed=len(idx),
        components=k,
        bits=n - k,
        largest=int(np.bincount(cc).max()),
        known_unseen=known - len(idx),
    )


def graph_grid():
    for m in SIZES:
        tables = {name: operation(m, name) for name in OPERATIONS}
        for c, seed in product(DENSITIES, range(8100, 8116)):
            idx = observed(m, c, seed)
            for name, base in tables.items():
                stats = statistics(base, idx)
                target, accuracy = prediction(name, c)
                yield dict(
                    m=m,
                    c=c,
                    seed=seed,
                    base=name,
                    **stats,
                    information=stats["bits"] / m**2,
                    accuracy_fixed_mask=0.5 + 0.5 * stats["known_unseen"] / (m**3 - len(idx)),
                    accuracy_contribution=0.5
                    + 0.5 * stats["known_unseen"] / (m**3 * (1 - c / m)),
                    limit_information=target,
                    limit_accuracy=accuracy,
                )
        print("Completed graph masks at size", m, flush=True)


def exact_small():
    """Independently count posterior labels at m=2, then differentiate the mask sum."""
    m = 2
    pairs = m * m
    n = m**3
    signs = np.array(list(product((-1, 1), repeat=pairs)))
    for name in ("cyclic", "left", "constant"):
        base = operation(m, name)
        u, v = endpoints(base)
        outputs = signs[:, u] * signs[:, v]
        exact = []
        for mask in np.array(list(product((False, True), repeat=n))):
            chosen = np.flatnonzero(mask)
            info = statistics(base, chosen)
            # Distinct observed transcripts, each with exactly the same number of tables.
            groups = {}
            for labels in outputs:
                groups.setdefault(tuple(labels[mask]), []).append(labels[~mask])
            assert len({len(bucket) for bucket in groups.values()}) == 1
            bits = log2(len(groups))
            assert bits == info["bits"]
            correct = sum(
                np.maximum((np.array(g) == 1).sum(0), (np.array(g) == -1).sum(0)).sum()
                for g in groups.values()
            ) / len(signs)
            unknown = n - len(chosen) - info["known_unseen"]
            assert correct == info["known_unseen"] + 0.5 * unknown
            exact.append((len(chosen), bits, correct))
        counts, bits, correct = np.array(exact).T
        for p in (0.1, 0.3, 0.5, 0.8):
            weights = p**counts * (1 - p) ** (n - counts)
            entropy = weights @ bits / pairs
            derivative = (
                (weights * (counts / p - (n - counts) / (1 - p))) @ bits / (pairs * m)
            )
            acc = weights @ correct / (n * (1 - p))
            assert abs(acc - (1 - derivative / 2)) < 1e-12
            yield dict(
                base=name,
                m=m,
                p=p,
                c=m * p,
                masks=len(exact),
                tables=len(signs),
                bits_per_parameter=entropy,
                posterior_accuracy=acc,
                from_derivative=1 - derivative / 2,
            )


def signed_incidence(n, u, v, y):
    i = np.arange(len(u))
    return csr_matrix(
        (np.r_[np.ones(len(u)), -y], (np.r_[i, i], np.r_[u, v])), shape=(len(u), n)
    )


def uniform_accuracy(acc, mask):
    return [float(acc[part].mean()) if part.any() else None for part in (mask, ~mask)]


def train_check(m, c, seed, name, starts=256, steps=STEPS):
    """Direct signed gradient updates vs an independent, unsigned covariance prediction."""
    idx = observed(m, c, seed)
    base = operation(m, name)
    n = m * m
    u, v = endpoints(base)
    mask = np.zeros(len(u), bool)
    mask[idx] = True
    a, b = u[mask], v[mask]
    rng = np.random.default_rng([803, m, seed, round(100 * c)])
    hidden = rng.choice([-1.0, 1.0], n)
    y = hidden[u] * hidden[v]
    w = rng.standard_normal((n, starts))
    D = signed_incidence(n, a, b, y[mask])
    # Construct the unsigned matrix separately, including repeated nonloop edges.
    adj = np.zeros((n, n))
    np.add.at(adj, (a, b), 1)
    np.add.at(adj, (b, a), 1)
    np.fill_diagonal(adj, 0.0)
    degree = adj.sum(1)
    rate = 1 / (2 * max(1.0, degree.max()))
    P = np.eye(n) - rate * (np.diag(degree) - adj)
    power = np.eye(n)
    cc = components(base, idx)[1]
    bayes = 0.5 + 0.5 * (cc[u[~mask]] == cc[v[~mask]]).mean()
    t = 0
    for k in steps:
        while t < k:
            w -= rate * (D.T @ (D @ w))
            t += 1
        if k == 1:
            power = P.copy()
        elif k > 1:
            if k & (k - 1):
                raise ValueError("Steps after zero must be consecutive powers of two")
            power = power @ power
        # Covariance of symmetry-adjusted weights, independent of the hidden signs.
        V = power @ power.T
        norms = np.sqrt(V.diagonal())
        rho = np.clip(V[u, v] / (norms[u] * norms[v]), -1.0, 1.0)
        theory = 0.5 + np.arcsin(rho) / np.pi
        assert np.all(theory[cc[u] != cc[v]] == 0.5)
        actual = (np.sign(w[u]) * np.sign(w[v])) == y[:, None]
        if np.any(w == 0.0):
            raise ArithmeticError("Sign tie")
        pred_train, pred_test = uniform_accuracy(theory, mask)
        train_by_start = actual[mask].mean(0)
        test_by_start = actual[~mask].mean(0)
        yield dict(
            m=m,
            c=c,
            seed=seed,
            base=name,
            observed=len(idx),
            starts=starts,
            rate=rate,
            step=k,
            pred_train=pred_train,
            pred_test=pred_test,
            mean_train=train_by_start.mean(),
            mean_test=test_by_start.mean(),
            se_train=train_by_start.std(ddof=1) / np.sqrt(starts),
            se_test=test_by_start.std(ddof=1) / np.sqrt(starts),
            optimal_test=bayes,
            unseen_with_overlap=np.mean(rho[~mask] > 0),
        )


def discrete_grid():
    for m, c, seed, name in product((8, 16), (0.5, 1.0, 2.0), range(8200, 8204), OPERATIONS):
        yield from train_check(m, c, seed, name)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("panel", choices=["small", "graph", "learning"])
    choice = parser.parse_args().panel
    rows = {"small": exact_small, "graph": graph_grid, "learning": discrete_grid}[choice]
    save(list(rows()), f"composition_{choice}.csv")
