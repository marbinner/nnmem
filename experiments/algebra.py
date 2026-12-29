"""Study 06. A family of finite algebra tasks with exact product-network error curves."""

from itertools import product
import numpy as np

from .shrinking import save

FAMILIES = ("identity", "linear", "shear", "half", "quarter", "mixed")
MIXED = (0, 2, 13, 4, 10, 7, 15, 11, 5, 12, 1, 3, 6, 9, 8, 14)
WIDTHS = (1, 3, 7, 15, 16, 24, 32, 39, 48, 51, 64, 96, 99, 128, 132, 256)


def permutation(name):
    """Each coordinate of a symbol is a bit, addition is coordinatewise mod 2."""
    x = np.arange(16)
    a, b = divmod(x, 4)
    A = np.array([0, 2, 3, 1])
    if name == "identity":
        return x
    if name == "mixed":
        return np.array(MIXED)
    if name == "linear":
        y = A[b]
    elif name == "shear":
        y = A[b] ^ (a == 3)
    elif name in ("half", "quarter"):
        y = np.where(a >= (2 if name == "half" else 3), A[A[b]], A[b])
    else:
        raise ValueError(name)
    return 4 * A[a] + y


def table(p):
    if not np.array_equal(np.sort(p), np.arange(len(p))) or len(p).bit_count() != 1:
        raise ValueError("Expected a permutation of 2**d symbols")
    return np.arange(len(p))[:, None] ^ p[None, :]


def labels(op, order):
    """Index left and right trees directly from the original binary table."""
    x, y, z = np.ogrid[tuple(slice(len(op)) for _ in range(3))]
    if order == "left":
        return op[op[x, y], z]
    if order == "right":
        return op[x, op[y, z]]
    raise ValueError(order)


def latin(t):
    n = len(t)
    return all(
        np.all(np.sort(np.moveaxis(t, i, -1), axis=-1) == np.arange(n)) for i in range(t.ndim)
    )


def characters(q):
    if q.bit_count() != 1:
        raise ValueError(q)
    h = np.ones((1, 1), dtype=np.int64)
    while len(h) < q:
        h = np.block([[h, h], [h, -h]])
    return h


def spectrum(p, order):
    """Matrix between centered character bases for the two positions."""
    q = len(p)
    if order == "left":
        return np.eye(q - 1)
    if order != "right":
        raise ValueError(order)
    h = characters(q)[1:]
    return h[:, p] @ h.T / q


def best_error(coeff, H):
    squares = np.sort(coeff.ravel() ** 2)[::-1]
    return squares[H:].sum() / squares.sum()


def factors(p, order, H=None, basis=None):
    """An optimal real rank-H predictor for normalized squared error."""
    q = len(p)
    h = characters(q)[:, 1:]
    m = spectrum(p, order)
    if basis is not None:
        m = m * np.isin(np.arange(1, q), basis)[:, None]
    u, v = np.nonzero(m)
    keep = np.argsort(-np.abs(m[u, v]), kind="stable")[:H]
    u, v = u[keep], v[keep]
    a = h[:, u]
    b = h[p][:, v] if order == "left" else h[:, v]
    c = h[p][:, v]
    d = h[:, u] * m[u, v] / q
    return a, b, c, d


def code_basis(p, order):
    """Select independent output characters, preferring sparser expansions."""
    costs = np.count_nonzero(spectrum(p, order), axis=1)
    span = {0}
    basis = []
    for k in np.argsort(costs, kind="stable") + 1:
        if k not in span:
            span |= {s ^ int(k) for s in span}
            basis.append(int(k))
    return basis


def polynomial(weights):
    """One hidden layer with activation (s**3 - 7*s)/6 on categorical inputs."""
    a, b, c, d = weights
    q, width = a.shape
    s = a[:, None, None, :] + b[None, :, None, :] + c[None, None, :, :]
    return (((s**3 - 7 * s) / 6).reshape(-1, width) @ d.T).reshape((q,) * 4)


def cube(factors):
    a, b, c, d = factors
    q, h = a.shape
    return (
        (a[:, None, :] * b[None, :, :]).reshape(q * q, h)
        @ (c[:, None, :] * d[None, :, :]).reshape(q * q, h).T
    ).reshape((q,) * 4)


def target(values, q):
    return np.eye(q)[values] - 1 / q


def compose(p, f, g):
    """Compose centered one-hot states or batches via a shared binary layer."""
    q = len(p)
    h = characters(q)[:, 1:]
    return ((f @ h) * (g @ h[p])) @ h.T / q


def exact_summary(p, name, order):
    q = len(p)
    op = table(p)
    words = labels(op, order)
    assert latin(op) and latin(words)
    equiv = np.mean(labels(op, "left") == labels(op, "right"))
    counts = np.bincount(p ^ np.arange(q), minlength=q)
    assert equiv == (counts @ counts) / q**2
    coeff = spectrum(p, order)
    rank = int(np.count_nonzero(coeff))
    truth = target(words, q)
    full = cube(factors(p, order))
    cubic = polynomial(factors(p, order))
    assert np.array_equal(full, cubic)
    code = factors(p, order, basis=code_basis(p, order))
    logits = cube(code)
    sorted_scores = np.sort(logits, axis=-1)
    min_gap = np.min(sorted_scores[..., -1] - sorted_scores[..., -2])
    assert np.array_equal(logits.argmax(-1), words) and min_gap > 0
    err = np.max(abs(full - truth))
    # Evaluate the same shared binary operation twice, with no intermediate labels.
    x, y, z = np.indices((q, q, q))
    u, v, w = [target(i, q) for i in (x, y, z)]
    pred = (
        compose(p, compose(p, u, v), w)
        if order == "left"
        else compose(p, u, compose(p, v, w))
    )
    depth_err = np.max(abs(pred - truth))
    assert max(err, depth_err) < 1e-12
    s = np.linalg.svd(truth.reshape(q * q, q * q), compute_uv=False)
    expected = np.sort(abs(coeff).ravel())[::-1]
    mismatch = max(abs(s / q - np.pad(expected, (0, len(s) - len(expected)))))
    assert mismatch < 1e-12 and np.count_nonzero(s > 1e-10) == rank
    grid = []
    for h in WIDTHS:
        result = cube(factors(p, order, h))
        actual = np.sum((result - truth) ** 2) / np.sum(truth**2)
        bound = best_error(coeff, h)
        optimum = (s[h:] @ s[h:]) / (s @ s)
        assert max(abs(actual - bound), abs(optimum - bound)) < 1e-12
        grid.append(
            dict(
                task=name,
                order=order,
                width=h,
                minimum=bound,
                reconstructed=actual,
                svd_bound=optimum,
            )
        )
    record = dict(
        task=name,
        order=order,
        associative=equiv,
        rank=rank,
        sufficient_class_width=code[0].shape[1],
        min_class_margin=min_gap,
        unit_terms=np.sum(abs(coeff) == 1),
        three_quarter_terms=np.sum(abs(coeff) == 0.75),
        half_terms=np.sum(abs(coeff) == 0.5),
        quarter_terms=np.sum(abs(coeff) == 0.25),
        width64_error=best_error(coeff, 64),
        max_svd_error=mismatch,
        max_reconstruction_error=err,
        max_composition_error=depth_err,
    )
    return record, grid


if __name__ == "__main__":
    records, curves = [], []
    for name, order in product(FAMILIES, ("left", "right")):
        row, curve = exact_summary(permutation(name), name, order)
        records.append(row)
        curves.extend(curve)
    save(records, "brackets_exact.csv")
    save(curves, "brackets_curves.csv")
