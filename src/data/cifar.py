"""Original CIFAR-10/100 images, stratified subsets, and non-IID client indices.

Images remain uint8 NCHW at their native 32 x 32 RGB resolution. Training-only
channel statistics are applied lazily by ``make_tensor_dataset``. The official
train/test boundary is never reshuffled. No augmentation or GPU is required.

Dataset format and published archive checksums:
https://www.cs.toronto.edu/~kriz/cifar.html
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import pickle
import tarfile
import urllib.request

import numpy as np


@dataclass(frozen=True)
class _CifarSpec:
    folder: str
    filename: str
    md5: str
    classes: int
    train_members: tuple[str, ...]
    test_member: str
    meta_member: str
    label_key: bytes
    names_key: bytes
    train_count: int = 50_000
    test_count: int = 10_000

    @property
    def url(self) -> str:
        return f"https://www.cs.toronto.edu/~kriz/{self.filename}"


_SPECS = {
    "cifar10": _CifarSpec(
        "cifar-10-batches-py", "cifar-10-python.tar.gz",
        "c58f30108f718f92721af3b95e74349a", 10,
        tuple(f"data_batch_{i}" for i in range(1, 6)),
        "test_batch", "batches.meta", b"labels", b"label_names",
    ),
    "cifar100": _CifarSpec(
        "cifar-100-python", "cifar-100-python.tar.gz",
        "eb9058c3a382ffc7106e4002c42a8d85", 100,
        ("train",), "test", "meta", b"fine_labels", b"fine_label_names",
    ),
}


@dataclass(frozen=True)
class CifarDatasetSplit:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    num_classes: int
    class_names: tuple[str, ...]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    train_indices: np.ndarray
    test_indices: np.ndarray
    source_url: str
    archive_md5: str


def stratified_indices(
    labels: np.ndarray, sample_count: int | None, seed: int = 7,
) -> np.ndarray:
    """Select an exact, deterministic proportional subset with every class.

    At least one example of each observed class is required. ``None`` retains
    every image in its official order. Indices refer to the original split.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels must be a nonempty one-dimensional array")
    if sample_count is None:
        return np.arange(len(labels), dtype=np.int64)
    if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)):
        raise ValueError("sample_count must be an integer or None")
    classes, counts = np.unique(labels, return_counts=True)
    if not len(classes) <= sample_count <= len(labels):
        raise ValueError(f"sample_count must be between {len(classes)} and {len(labels)}")
    if sample_count == len(labels):
        return np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    capacity = counts - 1
    quota = (sample_count - len(classes)) * capacity / capacity.sum()
    allocation = np.floor(quota).astype(np.int64) + 1
    remaining = int(sample_count - allocation.sum())
    # Random tie-breaking avoids a systematic preference for low label IDs.
    tie_order = rng.permutation(len(classes))
    order = tie_order[np.argsort(-(quota - np.floor(quota))[tie_order], kind="stable")]
    allocation[order[:remaining]] += 1
    selected = np.concatenate([
        rng.choice(np.flatnonzero(labels == label), size=int(count), replace=False)
        for label, count in zip(classes, allocation)
    ]).astype(np.int64)
    rng.shuffle(selected)
    return selected


def dirichlet_partition(
    labels: np.ndarray, num_clients: int, alpha: float = 0.1, seed: int = 7,
) -> list[np.ndarray]:
    """Class-wise Dirichlet allocation, using every selected image exactly once.

    Per-class client proportions are drawn from Dirichlet(alpha). Multinomial
    counts allocate complete examples. Empty clients are repaired by moving one
    randomly chosen example from the largest client; this bounded repair is
    recorded by the algorithm rather than duplicating or discarding examples.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("labels must be a nonempty one-dimensional array")
    if (isinstance(num_clients, bool)
            or not isinstance(num_clients, (int, np.integer))
            or not 1 <= num_clients <= len(labels)):
        raise ValueError("num_clients must be between one and number of samples")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    rng = np.random.default_rng(seed)
    clients: list[list[int]] = [[] for _ in range(num_clients)]
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        counts = rng.multinomial(len(indices), proportions)
        for client_id, indices_part in enumerate(np.split(indices, np.cumsum(counts)[:-1])):
            clients[client_id].extend(indices_part.tolist())
    for client_id in range(num_clients):
        if not clients[client_id]:
            donor = max(range(num_clients), key=lambda i: len(clients[i]))
            position = int(rng.integers(len(clients[donor])))
            clients[client_id].append(clients[donor].pop(position))
    result = []
    for indices in clients:
        array = np.asarray(indices, dtype=np.int64)
        rng.shuffle(array)
        result.append(array)
    return result


def _checksum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_archive(path: Path, spec: _CifarSpec) -> None:
    temporary = path.with_name(path.name + ".part")
    request = urllib.request.Request(spec.url, headers={"User-Agent": "zkVFL-CIFAR-experiment/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        if _checksum(temporary) != spec.md5:
            raise ValueError(f"Downloaded CIFAR archive failed its published MD5 check: {spec.url}")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_archive(path: Path, spec: _CifarSpec) -> tuple:
    # Only a checksum-verified official archive reaches pickle. No tar member is
    # extracted to disk, so archive paths and symlinks cannot write other files.
    if _checksum(path) != spec.md5:
        raise ValueError(f"CIFAR archive checksum mismatch: {path}; remove it and download again")
    with tarfile.open(path, "r:gz") as archive:
        def read(name: str) -> dict:
            member = archive.getmember(f"{spec.folder}/{name}")
            if not member.isfile() or member.size > 200_000_000:
                raise ValueError(f"Invalid CIFAR archive member: {member.name}")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"Missing CIFAR data member: {member.name}")
            with stream:
                return pickle.load(stream, encoding="bytes")

        train_batches = [read(member) for member in spec.train_members]
        test = read(spec.test_member)
        meta = read(spec.meta_member)
    x_train = np.concatenate([batch[b"data"] for batch in train_batches]).reshape(-1, 3, 32, 32)
    y_train = np.concatenate([np.asarray(batch[spec.label_key], dtype=np.int64) for batch in train_batches])
    x_test = np.asarray(test[b"data"]).reshape(-1, 3, 32, 32)
    y_test = np.asarray(test[spec.label_key], dtype=np.int64)
    names = tuple(name.decode("utf-8") if isinstance(name, bytes) else str(name)
                  for name in meta[spec.names_key])
    return x_train, y_train, x_test, y_test, names


def _validate_arrays(arrays: tuple, spec: _CifarSpec) -> None:
    x_train, y_train, x_test, y_test, names = arrays
    for images, labels, count in ((x_train, y_train, spec.train_count), (x_test, y_test, spec.test_count)):
        if images.shape != (count, 3, 32, 32) or images.dtype != np.uint8:
            raise ValueError("Invalid CIFAR image cache; delete its .npz file and reload")
        if labels.shape != (count,) or labels.dtype != np.int64:
            raise ValueError("Invalid CIFAR label cache; delete its .npz file and reload")
        if labels.min() < 0 or labels.max() >= spec.classes:
            raise ValueError("CIFAR labels outside the dataset's class range")
    if len(names) != spec.classes:
        raise ValueError("Invalid CIFAR class names")


def training_channel_statistics(images: np.ndarray) -> tuple[tuple, tuple]:
    """Population RGB statistics in [0,1], using bounded temporary memory."""
    if images.ndim != 4 or images.shape[1:] != (3, 32, 32) or len(images) == 0:
        raise ValueError("images must have nonempty NCHW shape (N,3,32,32)")
    total = np.zeros(3, dtype=np.float64)
    squared_total = np.zeros(3, dtype=np.float64)
    for start in range(0, len(images), 1024):
        values = images[start:start + 1024].astype(np.float64) / 255.0
        total += values.sum(axis=(0, 2, 3))
        squared_total += np.square(values).sum(axis=(0, 2, 3))
    count = len(images) * 32 * 32
    mean = total / count
    std = np.sqrt(np.maximum(squared_total / count - np.square(mean), 1e-12))
    return tuple(float(value) for value in mean), tuple(float(value) for value in std)


def load_cifar(
    dataset: str, data_dir: str | Path, *, download: bool = True,
    train_samples: int | None = None, test_samples: int | None = None,
    seed: int = 7,
) -> CifarDatasetSplit:
    """Load/cache official CIFAR, optionally taking reproducible class subsets.

    Archives (~170 MB) are checksum checked before decoding and retained. The
    derived .npz contains arrays only (``allow_pickle=False`` when read). Pass
    ``download=False`` for strictly offline use. Full-split sizes are 50k/10k.
    """
    name = dataset.lower().replace("-", "").replace("_", "")
    if name not in _SPECS:
        raise ValueError("dataset must be cifar10 or cifar100")
    spec = _SPECS[name]
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cache_path = directory / f"{name}-raw-v1.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            if str(cache["archive_md5"].item()) != spec.md5:
                raise ValueError(f"CIFAR cache provenance mismatch: {cache_path}")
            arrays = (cache["x_train"], cache["y_train"], cache["x_test"], cache["y_test"],
                      tuple(str(value) for value in cache["class_names"]))
    else:
        archive_path = directory / spec.filename
        if not archive_path.exists():
            if not download:
                raise FileNotFoundError(f"No CIFAR cache/archive in {directory}; enable download first")
            _download_archive(archive_path, spec)
        arrays = _read_archive(archive_path, spec)
        _validate_arrays(arrays, spec)
        temporary = cache_path.with_name(cache_path.name + ".part")
        try:
            with temporary.open("wb") as stream:
                np.savez(stream, x_train=arrays[0], y_train=arrays[1], x_test=arrays[2],
                         y_test=arrays[3], class_names=np.asarray(arrays[4]), archive_md5=spec.md5)
            os.replace(temporary, cache_path)
        finally:
            if temporary.exists():
                temporary.unlink()
    _validate_arrays(arrays, spec)
    x_train, y_train, x_test, y_test, class_names = arrays
    train_indices = stratified_indices(y_train, train_samples, seed)
    test_indices = stratified_indices(y_test, test_samples, seed + 1)
    # Avoid copying the complete original arrays when no subset was requested.
    if len(train_indices) != len(y_train):
        x_train, y_train = x_train[train_indices], y_train[train_indices]
    if len(test_indices) != len(y_test):
        x_test, y_test = x_test[test_indices], y_test[test_indices]
    mean, std = training_channel_statistics(x_train)
    return CifarDatasetSplit(name, x_train, y_train, x_test, y_test, spec.classes,
                             class_names, mean, std, train_indices, test_indices,
                             spec.url, spec.md5)


class CifarTensorDataset:
    """Pickleable map-style dataset, including for Windows DataLoader workers."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, mean: tuple, std: tuple):
        import torch

        if images.ndim != 4 or images.shape[1:] != (3, 32, 32) or images.dtype != np.uint8:
            raise ValueError("images must be uint8 NCHW CIFAR images")
        if np.asarray(labels).shape != (len(images),):
            raise ValueError("labels must match the image count")
        self.mean = torch.tensor(mean, dtype=torch.float32).reshape(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).reshape(3, 1, 1)
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or (self.std <= 0).any():
            raise ValueError("normalization statistics must be finite with positive std")
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        import torch

        tensor = torch.from_numpy(self.images[index]).to(dtype=torch.float32).div_(255.0)
        return (tensor - self.mean) / self.std, int(self.labels[index])


def make_tensor_dataset(images: np.ndarray, labels: np.ndarray, mean: tuple, std: tuple):
    """Create a CPU PyTorch Dataset with lazy normalization and no augmentation."""
    return CifarTensorDataset(images, labels, mean, std)
