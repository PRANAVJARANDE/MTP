"""Small synthetic image dataset for CPU-only CNN FL experiments."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImageDatasetSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def make_synthetic_image_classification(
    train_samples: int,
    test_samples: int,
    image_size: int,
    num_classes: int,
    seed: int,
    noise_scale: float = 0.35,
    prototype_strength: float = 1.0,
) -> ImageDatasetSplit:
    """Create simple class-pattern images for the NumPy CNN.

    The classes are deliberately learnable: vertical, horizontal, diagonal, and
    cross-like patterns are perturbed with Gaussian noise.
    """

    if num_classes > 4:
        raise ValueError("synthetic image generator supports up to 4 classes")

    rng = np.random.default_rng(seed)
    prototypes = _make_prototypes(image_size, num_classes) * prototype_strength
    x_train, y_train = _sample_images(rng, prototypes, train_samples, noise_scale)
    x_test, y_test = _sample_images(rng, prototypes, test_samples, noise_scale)

    mean = x_train.mean()
    std = x_train.std() + 1e-8
    x_train = ((x_train - mean) / std).astype(np.float64)
    x_test = ((x_test - mean) / std).astype(np.float64)

    return ImageDatasetSplit(
        x_train=x_train,
        y_train=y_train.astype(np.int64),
        x_test=x_test,
        y_test=y_test.astype(np.int64),
    )


def _make_prototypes(image_size: int, num_classes: int) -> np.ndarray:
    prototypes = np.zeros((num_classes, image_size, image_size), dtype=np.float64)
    center = image_size // 2

    if num_classes >= 1:
        prototypes[0, :, center - 1 : center + 1] = 1.0
    if num_classes >= 2:
        prototypes[1, center - 1 : center + 1, :] = 1.0
    if num_classes >= 3:
        for i in range(image_size):
            prototypes[2, i, i] = 1.0
            if i + 1 < image_size:
                prototypes[2, i, i + 1] = 0.7
    if num_classes >= 4:
        prototypes[3, :, center] = 1.0
        prototypes[3, center, :] = 1.0

    return prototypes


def _sample_images(
    rng: np.random.Generator,
    prototypes: np.ndarray,
    sample_count: int,
    noise_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    num_classes = prototypes.shape[0]
    labels = rng.integers(0, num_classes, size=sample_count)
    noise = rng.normal(loc=0.0, scale=noise_scale, size=(sample_count, *prototypes.shape[1:]))
    images = prototypes[labels] + noise
    return images[:, None, :, :], labels
