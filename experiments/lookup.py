"""Study 07. Controls using only the mask and training labels, no fitted scores."""

from itertools import product
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .below_chance import TASKS, full_interaction, task_labels
from .table_fit import TableConfig, target_from_labels, train_mask
from .shrinking import save


def projector(q, k):
    c = np.eye(q) - 1 / q
    proj = np.ones((1, 1))
    for _ in range(k):
        proj = np.kron(proj, c)
    return proj


def linear_completion(mask, observed):
    """Minimum-norm fit within the zero-line-sum subspace, for any trailing dimensions."""
    q = len(mask)
    p = projector(q, mask.ndim)
    s = mask.ravel()
    gram = p[np.ix_(s, s)]
    y = observed.reshape(s.sum(), -1)
    try:
        # Small positive pivots require a rank-revealing solve.
        factor, is_lower = cho_factor(gram)
        if np.min(abs(np.diag(factor))) < 1e-5:
            raise np.linalg.LinAlgError
        beta = cho_solve((factor, is_lower), y)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(gram, hermitian=True, rcond=1e-10) @ y
    result = (p[:, s] @ beta).reshape(*mask.shape, *observed.shape[1:])
    return result


def lookup(mask, observed):
    arr = np.zeros((*mask.shape, observed.shape[-1]))
    arr[mask] = observed
    return full_interaction(arr)


def metrics(pred, y, mask):
    q = len(y)
    test = pred[~mask]
    target = y[~mask]
    true = target.argmax(-1)
    tied = test >= test.max(-1, keepdims=True) - 1e-10
    frac = tied[np.arange(len(test)), true] / tied.sum(-1)
    energy = np.sum(target**2)
    return dict(
        acc=frac.mean(),
        ties=np.mean(tied.sum(-1) > 1),
        train_error=np.sum((pred[mask] - y[mask]) ** 2) / (mask.sum() * (1 - 1 / q)),
        test_error=np.sum((test - target) ** 2) / energy,
        corr=np.sum(test * target) / energy,
        power=np.sum(test * test) / energy,
    )


def checks():
    for seed in range(7100, 7108):
        mask = train_mask(TableConfig("mixed", "left", "relu", 256, seed, 0.25), 16)
        answers = [
            target_from_labels(task_labels(task, seed), 16, np.float64) for task in TASKS
        ]
        observed = np.stack([y[mask] for y in answers], axis=1)
        predictions = linear_completion(mask, observed)
        for i, (task, y) in enumerate(zip(TASKS, answers)):
            for name, pred in (
                ("lookup", lookup(mask, y[mask])),
                ("minimum_norm", predictions[..., i, :]),
            ):
                r = metrics(pred, y, mask)
                if name == "minimum_norm":
                    assert r["train_error"] < 1e-12
                yield dict(task=task, seed=seed, method=name, **r)


if __name__ == "__main__":
    data = list(checks())
    save(data, "lookup.csv")
    for task, method in product(TASKS, ("lookup", "minimum_norm")):
        rows = [r for r in data if r["task"] == task and r["method"] == method]
        print(
            task,
            method,
            *[
                round(np.mean([r[k] for r in rows]), 6)
                for k in ("acc", "ties", "train_error", "test_error", "corr", "power")
            ],
        )
