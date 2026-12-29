"""Study 09. Recovering an operation from a tied network trained on triples."""

import argparse
from collections import defaultdict
from itertools import product
from statistics import mean

import numpy as np

from .algebra import characters, labels, permutation, table
from .panels import run_panel, read_panel, check_keys
from .shrinking import save
from .table_fit import TableConfig, MODELS, pair, train_mask, train

FILE = "word_transfer.csv"


def anchor_loss(w, anchor, reverse=False, strength=0.1):
    """Return the binary example's loss and exact gradient for the tied layer."""
    i, j, target = anchor
    if reverse:
        i, j = j, i
    a, b, d = w
    q = len(a)
    h = a[i] * b[j]
    error = d @ h + 1 / q
    error[target] -= 1
    c = strength / (1 - 1 / q)
    delta = c * error
    back = d.T @ delta
    grad = np.zeros_like(w)
    grad[0, i] = back * b[j]
    grad[1, j] = back * a[i]
    grad[2] = np.outer(delta, h)
    return 0.5 * c * (error @ error), grad


def recover(triples, anchor, reverse=False):
    """Recover the discrete operation using exactly one labeled pair and a triple oracle.

    A right composition is a reversed left composition of the opposite operation.
    The answer never uses any other true label.
    """
    x, y, r = anchor
    if reverse:
        x, y = y, x
        triples = triples.transpose(2, 1, 0)
    q = len(triples)
    guessed_row = triples[x, y]
    proposals = triples[r]
    votes = np.zeros((q, q, q), np.int32)
    np.add.at(votes, (guessed_row[:, None], np.arange(q)[None, :], proposals), 1)
    collisions = q - len(np.unique(guessed_row))
    op = votes.argmax(-1)
    return op.T if reverse else op, collisions


def compose_hard(op, words, reverse=False):
    """Evaluate a discrete operation in either grouping."""
    if reverse:
        op = op.T
        words = words[:, ::-1]
    value = words[:, 0]
    for token in words.T[1:]:
        value = op[value, token]
    return value


def binary_scores(w, reverse=False):
    """Signed vectors after one application of the learned layer."""
    a, b, d = w
    q = len(a)
    output = (pair(a, b) @ d.T + 1 / q).reshape(q, q, q)
    return output.transpose(1, 0, 2) if reverse else output


def soft_words(w, words, reverse=False):
    """Use the vector output directly for the next merge, with no intermediate argmax."""
    a, b, d = w
    q = len(a)
    if reverse:
        words = words[:, ::-1]
    state = a[words[:, 0]]
    for t, tokens in enumerate(words.T[1:], start=1):
        soft = (state * b[tokens]) @ d.T + 1 / q
        if t < len(words.T) - 1:
            state = soft @ a
    return soft


def spectral_fit(scores, p):
    """Orthogonal least squares on the q-1 known binary target terms."""
    q = len(p)
    phi = characters(q)[1:].astype(float)
    coeff = np.einsum("ijk,ui,uj,uk->u", scores, phi, phi[:, p], phi, optimize=True) / (q * q)
    energy = np.sum((scores - 1 / q) ** 2) / q
    off = max(0.0, energy - coeff @ coeff)
    subset = np.clip(np.rint(coeff), -1, 1)
    sign = np.where(coeff >= 0.0, 1.0, -1.0)
    return dict(
        off_diagonal=off / (q - 1),
        distance_signed=(off + np.sum((coeff - sign) ** 2)) / (q - 1),
        distance_subset=(off + np.sum((coeff - subset) ** 2)) / (q - 1),
        missing_modes=int((subset == 0).sum()),
        negative_modes=int((subset < 0).sum()),
        **{f"mode_{i}": x for i, x in enumerate(coeff, 1)},
    )


def sample_words(q, k, seed):
    return np.random.default_rng([902, seed, k]).integers(q, size=(8192, k))


def evaluate(op, order, anchor, seed, mask, w=None, decoded=None):
    q = len(op)
    reverse = order == "right"
    if (w is None) == (decoded is None):
        raise ValueError("Pass one model")
    a, b, r = anchor
    y = labels(op, order)
    if w is not None:
        w = w.astype(np.float64)
        scores = binary_scores(w, reverse)
        net = MODELS["treeR" if reverse else "treeL"]
        out = net.forward(w)[0] + 1 / q
    else:
        scores = np.eye(q)[decoded]
        out = np.eye(q)[labels(decoded, order)]
    pairs = scores.argmax(-1)
    triples = out.argmax(-1)
    hit = pairs == op
    correct = bool(pairs[a, b] == r)
    result = dict(
        pair_acc=hit.mean(),
        other_pairs=(hit.sum() - int(correct)) / (hit.size - 1),
        anchor_acc=int(correct),
        binary_error=np.sum((scores - np.eye(q)[op]) ** 2) / (q * (q - 1)),
        train_acc=(triples[mask] == y[mask]).mean(),
        test_acc=(triples[~mask] == y[~mask]).mean(),
        full_triple_error=np.sum((out - np.eye(q)[y]) ** 2) / (q * q * (q - 1)),
    )
    for k in range(4, 8):
        words = sample_words(q, k, seed)
        true = compose_hard(op, words, reverse)
        vals = (
            compose_hard(decoded, words, reverse)
            if w is None
            else soft_words(w, words, reverse).argmax(-1)
        )
        result[f"length_{k}"] = (true == vals).mean()
    return result, scores, triples


def single(seed, order):
    p = permutation("mixed")
    op = table(p)
    reverse = order == "right"
    i, j = np.random.default_rng([901, seed]).integers(len(op), size=2)
    anchor = (i, j, op[i, j])
    cfg = TableConfig("mixed", order, "treeR" if reverse else "treeL", 32, seed, 0.25, 600)
    mask = train_mask(cfg, len(op))
    oracle = None
    for mode in ("none", "loss", "decode"):
        collisions = None
        if mode == "decode":
            decoded, collisions = recover(oracle, anchor, reverse)
            result, scores, _ = evaluate(op, order, anchor, seed, mask, decoded=decoded)
        else:
            extra = None
            if mode == "loss":

                def extra(w):
                    return anchor_loss(w, anchor, reverse)[1]

            _, _, w = train(cfg, extra_gradient=extra, keep_weights=True)
            result, scores, top = evaluate(op, order, anchor, seed, mask, w=w)
            if mode == "none":
                oracle = top
        yield dict(
            mode=mode,
            anchor_x=i,
            anchor_y=j,
            anchor_value=anchor[2],
            collisions=collisions,
            **result,
            **spectral_fit(scores, p),
        )


def settings():
    for seed, order in product(range(9100, 9164), ("left", "right")):
        yield dict(seed=seed, order=order)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["order"], r["mode"]].append(r)
    for (order, mode), g in groups.items():
        assert [int(r["seed"]) for r in g] == list(range(9100, 9164))
        keys = [
            k
            for k in g[0]
            if k not in ("order", "mode", "seed", "anchor_x", "anchor_y", "anchor_value")
            and not k.startswith("mode_")
        ]
        summary = {}
        for k in keys:
            vals = [float(r[k]) for r in g if r[k]]
            assert np.isfinite(vals).all()
            summary[k] = mean(vals) if vals else None
        yield dict(
            order=order,
            mode=mode,
            n=len(g),
            all_pairs=sum(float(r["pair_acc"]) == 1 for r in g),
            no_pairs=sum(float(r["pair_acc"]) == 0 for r in g),
            perfect_triples=sum(
                float(r["test_acc"]) == float(r["train_acc"]) == 1 for r in g
            ),
            **summary,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        rows = read_panel(FILE)
        check_keys(rows, list(settings()), 3)
    else:
        rows = run_panel(FILE, settings(), single, 3, args.resume, interval=4)
    save(list(summarize(rows)), "word_transfer_summary.csv")
