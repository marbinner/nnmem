"""Small, full-batch table-completion experiments with explicit gradients.

The networks see categorical input indices. No group tables, characters or
intermediate targets are used in the forward or backward passes.
"""

from dataclasses import dataclass, asdict
import numpy as np

from .algebra import labels, table, permutation


def pair(u, v):
    return (u[:, None, :] * v[None, :, :]).reshape(len(u) * len(v), -1)


def unpair(delta, u, v):
    t = delta.reshape(len(u), len(v), -1)
    return np.einsum("ijh,jh->ih", t, v), np.einsum("ijh,ih->jh", t, u)


class Product:
    """Sum of width H many products on the three input slots, with vector outputs."""

    n = 4
    power = 4
    scale = 0.10

    @staticmethod
    def forward(w):
        a, b, c, d = w
        q = len(a)
        p = pair(a, b)
        r = pair(c, d)
        out = (p @ r.T).reshape((q,) * 4)

        def grad(g):
            g = g.reshape(q * q, q * q)
            return np.stack([*unpair(g @ r, a, b), *unpair(g.T @ p, c, d)])

        return out, grad


class Compose:
    """Apply a single learned bilinear operation twice to a sequence."""

    n = 3
    power = 3
    scale = 0.65

    def __init__(self, reverse=False):
        self.reverse = reverse

    def forward(self, w):
        a, b, d = w
        q = len(a)
        # Predicted centered intermediate + uniform vector = soft input code.
        p = pair(a, b)
        intermediate = p @ d.T + 1 / q
        carry = intermediate @ a
        r = pair(b, d)
        out = (carry @ r.T).reshape((q,) * 4)
        if self.reverse:
            # C(C(z,y),x) represents B(x,B(y,z)) with B(s,t)=C(t,s).
            out = out.transpose(2, 1, 0, 3)

        def grad(g):
            if self.reverse:
                g = g.transpose(2, 1, 0, 3)
            g = g.reshape(q * q, q * q)
            ds = g @ r
            db1, dd1 = unpair(g.T @ carry, b, d)
            di = ds @ a.T
            da2, db2 = unpair(di @ d, a, b)
            return np.stack([intermediate.T @ ds + da2, db1 + db2, dd1 + di.T @ p])

        return out, grad


class Additive:
    """One hidden layer on three concatenated one-hot vectors."""

    n = 4
    scale = 0.10

    def __init__(self, act):
        self.act = act
        self.power = 4 if act == "cubic" else 2

    def forward(self, w):
        a, b, c, d = w
        q, h = a.shape
        z = a[:, None, None, :] + b[None, :, None, :] + c[None, None, :, :]
        if self.act == "cubic":
            z2 = z * z
            f = z * z2
            derivative = 3 * z2
        elif self.act == "relu":
            f = np.maximum(0, z)
            derivative = z > 0
        else:
            raise ValueError(self.act)
        out = (f.reshape(-1, h) @ d.T).reshape((q,) * 4)

        def grad(g):
            g = g.reshape(-1, q)
            df = (g @ d).reshape(z.shape) * derivative
            return np.stack(
                [df.sum((1, 2)), df.sum((0, 2)), df.sum((0, 1)), g.T @ f.reshape(-1, h)]
            )

        return out, grad


MODELS = {
    "product": Product(),
    "treeL": Compose(),
    "treeR": Compose(True),
    "cubic": Additive("cubic"),
    "relu": Additive("relu"),
}


def initialize(cfg, q):
    rng = np.random.default_rng([603, cfg.seed])
    net = MODELS[cfg.model]
    s = (net.scale / np.sqrt(q * cfg.width)) ** (1 / net.power)
    if cfg.model == "cubic":
        s /= (np.sqrt(15 * 27)) ** 0.25
    return (cfg.scale * s * rng.standard_normal((net.n, q, cfg.width))).astype(cfg.dtype)


@dataclass(frozen=True)
class TableConfig:
    task: str
    order: str
    model: str
    width: int
    seed: int
    fraction: float = 0.5
    steps: int = 1000
    rate: float = 0.025
    decay: float = 0.0
    scale: float = 1.0
    mask: str = "random"
    objective: str = "square"
    dtype: str = "float32"


def train_mask(cfg, q):
    rng = np.random.default_rng([602, cfg.seed])
    if cfg.mask == "random":
        idx = rng.permutation(q**3)[: round(q**3 * cfg.fraction)]
        m = np.zeros(q**3, dtype=bool)
        m[idx] = True
        return m.reshape((q,) * 3)
    if cfg.mask in ("xy", "yz", "xz"):
        mask = np.zeros(q * q, dtype=bool)
        mask[rng.permutation(q * q)[: round(q * q * cfg.fraction)]] = True
        d = {"xy": 2, "yz": 0, "xz": 1}[cfg.mask]
        return np.broadcast_to(np.expand_dims(mask.reshape(q, q), d), (q,) * 3)
    raise ValueError(cfg.mask)


def truth(cfg):
    p = permutation(cfg.task)
    return labels(table(p), cfg.order)


def measure(out, truth, mask):
    if not np.any(mask):
        return None, None
    q = len(out)
    err = out[mask] - target_from_labels(truth[mask], q, out.dtype)
    return np.sum(err * err, dtype=np.float64) / (mask.sum() * (1 - 1 / q)), np.mean(
        out[mask].argmax(-1) == truth[mask]
    )


def target_from_labels(labels, q, dtype):
    return (np.eye(q, dtype=dtype) - 1 / q)[labels]


def train(
    cfg,
    values=None,
    initial=None,
    checkpoints=(0, 1, 10, 25, 50, 100, 200, 500, 1000),
    keep_weights=False,
    extra_gradient=None,
    observer=None,
):
    """Table gradients use the mask. An optional extra gradient adds supervision."""
    if values is None:
        values = truth(cfg)
    q = len(values)
    net = MODELS[cfg.model]
    mask = train_mask(cfg, q)
    n = int(mask.sum())
    if n == 0:
        raise ValueError("Empty training set")
    weights = initialize(cfg, q) if initial is None else initial.copy()
    y = target_from_labels(values, q, weights.dtype)
    m, v = np.zeros_like(weights), np.zeros_like(weights)
    losses = []
    first_low = first_perfect = -1
    count = n * (1 - 1 / q)
    train_rows = mask[..., None]
    steps = set(checkpoints) | {cfg.steps}
    for k in range(cfg.steps + 1):
        out, back = net.forward(weights)
        delta = (out - y) * train_rows
        train_err = np.sum(delta * delta, dtype=np.float64) / count
        if not np.isfinite(train_err):
            raise FloatingPointError((cfg, k))
        if first_low < 0 and train_err <= 0.05:
            first_low = k
        train_acc = None
        if first_perfect < 0 or k in steps:
            train_acc = ((out.argmax(-1) == values) & mask).sum() / n
            if train_acc == 1 and first_perfect < 0:
                first_perfect = k
        if k in steps:
            if observer is not None:
                observer(k, out.copy())
            val_loss, val_acc = measure(out, values, ~mask)
            losses.append(
                dict(
                    step=k,
                    train_error=train_err,
                    train_acc=train_acc,
                    test_error=val_loss,
                    test_acc=val_acc,
                )
            )
        if k == cfg.steps:
            break
        if cfg.objective == "square":
            grad = back(delta / count)
        elif cfg.objective == "ce":
            prob = np.exp(out - out.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            grad = back(((prob - (y + 1 / q)) * train_rows) / n)
        else:
            raise ValueError(cfg.objective)
        if extra_gradient is not None:
            grad += extra_gradient(weights)
        # Adam with optional decoupled weight decay.
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        weights *= 1 - cfg.rate * cfg.decay
        weights -= (
            (cfg.rate / (1 - 0.9 ** (k + 1)))
            * m
            / (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
        )
    report = dict(
        **asdict(cfg),
        n_train=n,
        first_error=first_low,
        first_perfect=first_perfect,
        **losses[-1],
    )
    return (report, losses, weights) if keep_weights else (report, losses)
