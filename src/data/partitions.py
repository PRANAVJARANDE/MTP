"""Client data partitioning for vanilla FL."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClientDataset:
    client_id: int
    x: np.ndarray
    y: np.ndarray

    @property
    def sample_count(self) -> int:
        return int(self.y.shape[0])


def iid_partition(
    x: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    seed: int,
) -> list[ClientDataset]:
    """Split data approximately evenly across clients."""

    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if len(y) < num_clients:
        raise ValueError("number of samples must be at least num_clients")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    index_splits = np.array_split(indices, num_clients)

    return [
        ClientDataset(client_id=i, x=x[client_indices], y=y[client_indices])
        for i, client_indices in enumerate(index_splits)
    ]


def label_skew_partition(
    x: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    seed: int,
    major_fraction: float = 0.70,
) -> list[ClientDataset]:
    """Create a non-IID label-skew split.

    Each client receives mostly one preferred label plus a smaller mixed share.
    This keeps Phase 3-style heterogeneity available for the full zkVFL runner
    without needing external datasets.
    """

    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if not 0 < major_fraction < 1:
        raise ValueError("major_fraction must be in (0, 1)")

    rng = np.random.default_rng(seed)
    labels = np.unique(y)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for label in labels:
        label_indices = np.where(y == label)[0]
        rng.shuffle(label_indices)
        chunks = np.array_split(label_indices, num_clients)
        for client_id, chunk in enumerate(chunks):
            preferred_client = int(label) % num_clients
            target = preferred_client if rng.random() < major_fraction else client_id
            client_indices[target].extend(int(idx) for idx in chunk)

    all_indices = np.arange(len(y))
    for client_id, indices in enumerate(client_indices):
        if not indices:
            fallback_idx = int(rng.choice(all_indices))
            indices.append(fallback_idx)
        rng.shuffle(indices)

    return [
        ClientDataset(
            client_id=i,
            x=x[np.asarray(indices, dtype=np.int64)],
            y=y[np.asarray(indices, dtype=np.int64)],
        )
        for i, indices in enumerate(client_indices)
    ]
