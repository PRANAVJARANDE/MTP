"""Synthetic classification data for the CPU-only Phase 2 baseline."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DatasetSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def make_synthetic_classification(
    train_samples: int,
    test_samples: int,
    num_features: int,
    num_classes: int,
    seed: int,
) -> DatasetSplit:
    """Create a linearly learnable multiclass dataset.

    The generated data is intentionally small and dependency-free. It lets Phase
    2 validate the FL mechanics before heavier image datasets are introduced.
    """

    rng = np.random.default_rng(seed)
    class_means = rng.normal(loc=0.0, scale=3.0, size=(num_classes, num_features))

    x_train, y_train = _sample_split(rng, class_means, train_samples)
    x_test, y_test = _sample_split(rng, class_means, test_samples)

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-8

    return DatasetSplit(
        x_train=((x_train - mean) / std).astype(np.float64),
        y_train=y_train.astype(np.int64),
        x_test=((x_test - mean) / std).astype(np.float64),
        y_test=y_test.astype(np.int64),
    )


def _sample_split(
    rng: np.random.Generator,
    class_means: np.ndarray,
    sample_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    num_classes, num_features = class_means.shape
    labels = rng.integers(0, num_classes, size=sample_count)
    noise = rng.normal(loc=0.0, scale=1.5, size=(sample_count, num_features))
    features = class_means[labels] + noise
    return features, labels
