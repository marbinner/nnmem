"""Exact ambiguity in a binary layer observed through its second application."""

from collections import deque
from itertools import product

import numpy as np

from .algebra import FAMILIES, characters, permutation, table, labels
from .shrinking import save


def support(p):
    """Nonconstant Walsh indices linked by the permutation, computed as integers."""
    phi = characters(len(p))[1:]
    edges = phi[:, p] @ phi.T
    return edges != 0


def parts(matrix):
    """Each component leaves a sign or, on a bipartite component, a real scale."""
    matrix = matrix | matrix.T
    colors = np.zeros(len(matrix), int)
    for start in range(len(matrix)):
        if colors[start]:
            continue
        colors[start] = 1
        queue = deque([start])
        two_color = True
        nodes = []
        while queue:
            v = queue.popleft()
            nodes.append(v)
            for u in np.flatnonzero(matrix[v]):
                if colors[u] == 0:
                    colors[u] = -colors[v]
                    queue.append(u)
                elif colors[u] == colors[v]:
                    two_color = False
        yield np.array(nodes), colors[nodes], two_color


def candidate(p, scales, zero_mass=False):
    """Uncentered pair predictions of one root, including the alternate mean branch."""
    q = len(p)
    phi = characters(q)
    values = np.r_[int(not zero_mass), scales]
    transform = (phi.T * values) @ phi / q
    return transform[table(p)]


def apply_twice(scores, reverse=False):
    q = len(scores)
    if reverse:
        scores = scores.transpose(1, 0, 2)
    out = (scores.reshape(-1, q) @ (scores - 1 / q).reshape(q, -1)).reshape((q,) * 4) + 1 / q
    if reverse:
        out = out.transpose(2, 1, 0, 3)
    return out


def review(p):
    q = len(p)
    phi = characters(q)
    nodes = list(parts(support(p)))
    orbits = len(nodes)
    continuous = sum(int(bip) for _, _, bip in nodes)
    # Direct sign enumeration independent of graph traversal.
    signs = np.array(list(product((-1, 1), repeat=q - 1)), np.int16)
    edges = support(p)
    valid = np.ones(len(signs), bool)
    for i, j in np.argwhere(edges):
        valid &= signs[:, i] == signs[:, j]
    assert valid.sum() == 2**orbits
    # First row suffices to test translation, since all columns are translates.
    rows = np.c_[np.ones(len(signs), np.int16), signs] @ phi
    categorical = rows.min(1) >= 0
    assert categorical.sum() == q
    shifts = sum(np.array_equal(p[np.arange(q) ^ a], p ^ a) for a in range(q))
    assert np.sum(categorical & valid) == shifts
    for i in np.unique(np.linspace(0, len(signs) - 1, 9).astype(int)):
        for branch in (False, True):
            scores = candidate(p, signs[i], branch)
            for rev in (False, True):
                target = np.eye(q)[labels(table(p), "right" if rev else "left")]
                assert np.array_equal(apply_twice(scores, rev), target) == (
                    not rev or valid[i]
                )
    return dict(
        left_signs=len(signs),
        left_symbols=int(categorical.sum()),
        right_edges=int(edges.sum()),
        right_components=orbits,
        right_free_scales=continuous,
        right_signs=int(valid.sum()),
        right_symbols=int(shifts),
    )


def stability(blocks):
    """Bounds for the projected, centered left-composition problem.

    blocks has shape (d+1,d,d) and is indexed by Walsh modes of the second slot.
    The zeroth block has target zero.
    """
    q, d, _ = blocks.shape
    assert q == d + 1
    ix = np.arange(d)
    diag = blocks[ix + 1, ix, ix]
    loss = blocks[:, None] @ blocks[None, :]
    loss[ix + 1, ix + 1, ix, ix] -= 1
    epsilon = np.linalg.norm(loss)
    residual = blocks.copy()
    residual[ix + 1, ix, ix] = 0
    off = np.linalg.norm(residual) ** 2
    dist = off + np.sum((abs(diag) - 1) ** 2)
    bound = None
    off_bound = None
    if epsilon < np.sqrt(2) - 1:
        off_bound = 2 * epsilon**2 * (1 + epsilon) / (1 - (1 + np.sqrt(2)) * epsilon) ** 2
        bound = off_bound + (epsilon + off_bound / 2) ** 2
    return dict(epsilon=epsilon, off=off, distance=dist, off_bound=off_bound, bound=bound)


def projected_blocks(scores, p):
    """Restrict to zero-sum first inputs, remove output mean, transform slot two."""
    q = len(p)
    h = characters(q)
    return np.einsum("xyz,iz,jy,kx->jik", scores, h[1:], h[:, p], h[1:], optimize=True) / (
        q * q
    )


if __name__ == "__main__":
    save([dict(task=task, **review(permutation(task))) for task in FAMILIES], "roots.csv")
