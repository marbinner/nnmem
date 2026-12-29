"""Small operation tables for controlled composition tests, with independent slot names."""

from functools import lru_cache
import numpy as np

from .algebra import labels, latin, permutation, table
from .composition import operation

ABELIAN = {
    "bits": (2, 2, 2, 2),
    "c4_c2_c2": (4, 2, 2),
    "c4_c4": (4, 4),
    "c8_c2": (8, 2),
    "cyclic": (16,),
}
GROUPS = (*ABELIAN, "dihedral", "d8_c2", "q8_c2")
TASKS = (*GROUPS, "octonions", "mixed_right", "random")


def cyclic(n):
    x = np.arange(n)
    return (x[:, None] + x[None, :]) % n


def direct(*tables):
    if not tables:
        raise ValueError("Supply at least one table")
    t = tables[0]
    for y in tables[1:]:
        q = len(y)
        t = (t[:, None, :, None] * q + y[None, :, None, :]).reshape((len(t) * q,) * 2)
    return t


@lru_cache(maxsize=None)
def basis_product(dim, i, j):
    """Return sign (+/-1) and basis index in a Cayley–Dickson algebra.

    (a,b)(c,d) = (ac - conjugate(d)b, da + b conjugate(c)).
    """
    if dim == 1:
        return 1, 0
    if dim <= 0 or dim.bit_count() != 1 or not (0 <= i < dim and 0 <= j < dim):
        raise ValueError((dim, i, j))
    half = dim // 2
    if i < half and j < half:
        return basis_product(half, i, j)
    if i < half:
        sign, index = basis_product(half, j - half, i)
        return sign, index + half
    if j < half:
        sign, index = basis_product(half, i - half, j)
        return (-sign if j else sign), index + half
    sign, index = basis_product(half, j - half, i - half)
    return (sign if j != half else -sign), index


def signed_units(dim):
    """0,...,dim-1 denote positive units. Adding dim changes the sign."""
    t = np.empty((dim, dim), int)
    for i, j in np.ndindex(t.shape):
        sign, index = basis_product(dim, i, j)
        t[i, j] = index + dim * (sign < 0)
    return np.block([[t, t ^ dim], [t ^ dim, t]])


def binary(task):
    if task in ABELIAN:
        return direct(*(cyclic(n) for n in ABELIAN[task]))
    if task == "dihedral":
        return operation(16, "dihedral")
    if task == "d8_c2":
        return direct(operation(8, "dihedral"), cyclic(2))
    if task == "q8_c2":
        return direct(signed_units(4), cyclic(2))
    if task == "octonions":
        return signed_units(8)
    if task == "mixed_right":
        return table(permutation("mixed"))
    raise ValueError(task)


def answers(task, seed):
    if task == "random":
        target = np.random.default_rng([721, seed]).permutation(np.arange(16**3) % 16)
        return target.reshape((16,) * 3)
    y = labels(binary(task), "right" if task == "mixed_right" else "left")
    assert latin(y)
    return y


def rename(y, seed):
    """Use independent input and output permutations. Match them across operations."""
    q = len(y)
    rng = np.random.default_rng([722, seed])
    slots = np.ix_(*(rng.permutation(q) for _ in range(y.ndim)))
    order = rng.permutation(q)
    return order[y[slots]]
