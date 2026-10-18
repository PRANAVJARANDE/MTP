"""Unpredictable server audit choices with a small NumPy-compatible API.

Public seeds are appropriate for reproducing the training schedule. Audit
challenges instead draw from the operating system through SystemRandom, so a
client cannot derive the challenged clients, layers or samples before committing.
"""

from __future__ import annotations

import math
from numbers import Integral
import secrets

import numpy as np


def _int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


class SecureGenerator:
    """OS-backed choice, integer and permutation draws; accepts no public seed.

    Weighted sampling without replacement draws sequentially from the weights
    of the remaining entries, renormalizing after each draw. As in NumPy, these
    weights are initial draw probabilities, not marginal inclusion probabilities.
    """

    def __init__(self) -> None:
        self._rng = secrets.SystemRandom()

    def integers(self, low: int, high: int | None = None) -> int:
        low = _int(low, "low")
        if high is None:
            low, high = 0, low
        else:
            high = _int(high, "high")
        if low >= high:
            raise ValueError("low must be less than high")
        return self._rng.randrange(low, high)

    def permutation(self, n) -> np.ndarray:
        if isinstance(n, Integral) and not isinstance(n, (bool, np.bool_)):
            count = _int(n, "n")
            if count < 0:
                raise ValueError("n must be non-negative")
            values = list(range(count))
            self._rng.shuffle(values)
            return np.asarray(values, dtype=np.int64)
        values = np.asarray(n)
        if values.ndim != 1:
            raise ValueError("permutation expects an integer or one-dimensional population")
        indices = list(range(len(values)))
        self._rng.shuffle(indices)
        return values[indices].copy()

    def choice(self, a, size=None, replace: bool = True, p=None):
        if not isinstance(replace, (bool, np.bool_)):
            raise ValueError("replace must be boolean")
        if isinstance(a, Integral) and not isinstance(a, (bool, np.bool_)):
            count = _int(a, "population size")
            if count < 0:
                raise ValueError("population size must be non-negative")
            population = np.arange(count, dtype=np.int64)
        else:
            population = np.asarray(a)
            if population.ndim != 1:
                raise ValueError("population must be an integer or one-dimensional sequence")
            count = len(population)

        if size is None:
            shape, requested = None, 1
        else:
            dimensions = size if isinstance(size, tuple) else (size,)
            shape = tuple(_int(dimension, "size") for dimension in dimensions)
            if any(dimension < 0 for dimension in shape):
                raise ValueError("size dimensions must be non-negative")
            requested = math.prod(shape)
        if requested and count == 0:
            raise ValueError("cannot choose from an empty population")
        if not replace and requested > count:
            raise ValueError("sample size exceeds population without replacement")

        weights = None
        if p is not None:
            probabilities = np.asarray(p, dtype=np.float64)
            if probabilities.ndim != 1 or len(probabilities) != count:
                raise ValueError("probabilities must match the population")
            if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0) or np.any(probabilities > 1):
                raise ValueError("probabilities must be finite and in [0, 1]")
            weights = [float(value) for value in probabilities]
            total = math.fsum(weights)
            if not math.isclose(total, 1.0, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("probabilities must sum to one")
            if not replace and requested > sum(weight > 0 for weight in weights):
                raise ValueError("too few positive-probability entries for this sample")

        available = list(range(count))
        selected = []
        for _ in range(requested):
            if weights is None:
                position = self._rng.randrange(len(available))
            else:
                draw = self._rng.random() * math.fsum(weights)
                cumulative = 0.0
                position = -1
                for index, weight in enumerate(weights):
                    cumulative += weight
                    if weight > 0 and draw < cumulative:
                        position = index
                        break
                if position == -1:
                    # Float addition can place a draw at the final rounded
                    # boundary. Keep the fallback inside the positive support.
                    position = next(index for index in range(len(weights) - 1, -1, -1) if weights[index] > 0)
            selected.append(available[position])
            if not replace:
                available.pop(position)
                if weights is not None:
                    weights.pop(position)

        result = population[selected]
        if shape is None:
            value = result[0]
            return value.item() if isinstance(value, np.generic) else value
        return result.reshape(shape)
