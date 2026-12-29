"""Public image data for study 04. Reads IDX or fixed binary records, never pickles."""

from functools import lru_cache
from pathlib import Path
import argparse
import gzip
import hashlib
import shutil
import struct
import tarfile
import tempfile
import urllib.request

import numpy as np

CACHE = Path(__file__).resolve().parents[1] / "data"
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FASHION_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
)
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"

FILES = {
    "mnist-train.gz": (
        MNIST_URL + "train-images-idx3-ubyte.gz",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    ),
    "mnist-labels.gz": (
        MNIST_URL + "train-labels-idx1-ubyte.gz",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
    "fashion-train.gz": (
        FASHION_URL + "train-images-idx3-ubyte.gz",
        "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    ),
    "fashion-labels.gz": (
        FASHION_URL + "train-labels-idx1-ubyte.gz",
        "25c81989df183df01b3e8a0aad5dffbe",
    ),
    "cifar10.tar.gz": (CIFAR_URL, "c32a1d4ab5d03f1284b67883e8d87530"),
}


def check(path, checksum):
    """Compare with the dataset's distribution checksum to detect incomplete files."""
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != checksum:
            raise ValueError(f"Data checksum mismatch for {path.name}")


def fetch():
    CACHE.mkdir(exist_ok=True)
    for name, (url, checksum) in FILES.items():
        target = CACHE / name
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
                partial = Path(tmp) / name
                with (
                    urllib.request.urlopen(url, timeout=120) as src,
                    partial.open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst)
                check(partial, checksum)
                partial.rename(target)
        else:
            check(target, checksum)
        print("Verified", name)


def idx(name, start, count, images):
    path = CACHE / (name + ("-train.gz" if images else "-labels.gz"))
    check(path, FILES[path.name][1])
    with gzip.open(path) as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != (2051 if images else 2049) or n != 60000:
            raise ValueError("Unexpected IDX format")
        if images and struct.unpack(">II", f.read(8)) != (28, 28):
            raise ValueError("Unexpected shape")
        size = 28**2 if images else 1
        f.seek(start * size, 1)
        buf = np.frombuffer(f.read(count * size), np.uint8)
    return buf.reshape((count, 1, 28, 28) if images else (count,))


@lru_cache(maxsize=2)
def load(name, split):
    """The first 20k IDX rows are reserved for development. Use CIFAR only for confirmation."""
    if split not in ("dev", "confirm"):
        raise ValueError(split)
    if name == "cifar":
        if split != "confirm":
            raise ValueError("CIFAR-10 is held out for confirmation")
        path = CACHE / "cifar10.tar.gz"
        check(path, FILES[path.name][1])
        records = np.empty((50000, 3073), dtype=np.uint8)
        with tarfile.open(path, mode="r:gz") as archive:
            for j in range(5):
                buf = archive.extractfile(f"cifar-10-batches-bin/data_batch_{j + 1}.bin")
                with buf:
                    records[j * 10000 : (j + 1) * 10000] = np.frombuffer(
                        buf.read(), np.uint8
                    ).reshape(10000, 3073)
        return records[:, 1:].reshape(50000, 3, 32, 32), records[:, 0]
    if name not in ("mnist", "fashion"):
        raise ValueError(name)
    start, count = (0, 20000) if split == "dev" else (20000, 40000)
    return idx(name, start, count, True), idx(name, start, count, False)


def subset(name, split, seed, n):
    images, labels = load(name, split)
    rng = np.random.default_rng([700, seed])
    idx = rng.choice(len(images), n, replace=False)
    return images[idx].astype(np.float64) / 255.0, labels[idx].astype(int)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        fetch()
    else:
        parser.print_help()
