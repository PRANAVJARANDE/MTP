"""Pruning-based selection of logical CNN layers for training proofs."""

import math
from collections.abc import Mapping, Sequence

import numpy as np

from src.models.numpy_cnn import Params


CNN_LAYER_GROUPS: dict[str, tuple[str, ...]] = {
    "conv": ("conv_w", "conv_b"),
    "fc": ("fc_w", "fc_b"),
}


def layer_importance_from_gradients(
    gradient_sums: Params,
    layer_groups: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, float]:
    """Return I_l = ||G_l||_2 / sum_k ||G_k||_2.

    A layer includes its weights and biases, so its norm is the Euclidean
    norm of their concatenation. By default the NumPy CNN's tensors are
    grouped into conv and fc; other tensor names remain individual layers.
    Explicit groups must partition all supplied gradient tensors.
    Zero gradients yield zero importance for every layer.
    """

    if not gradient_sums:
        raise ValueError("gradient_sums must contain at least one tensor")
    arrays: dict[str, np.ndarray] = {}
    for name, value in gradient_sums.items():
        if not isinstance(name, str) or not name:
            raise ValueError("gradient tensor names must be nonempty strings")
        array = np.asarray(value, dtype=np.float64)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"gradient tensor {name!r} contains non-finite values")
        arrays[name] = array

    if layer_groups is None:
        groups: dict[str, tuple[str, ...]] = {}
        assigned: set[str] = set()
        for name, members in CNN_LAYER_GROUPS.items():
            present = tuple(member for member in members if member in arrays)
            if present:
                groups[name] = present
                assigned.update(present)
        for name in arrays:
            if name not in assigned:
                if name in groups:
                    raise ValueError(f"gradient tensor {name!r} conflicts with a logical layer name")
                groups[name] = (name,)
    else:
        groups = {}
        assigned = set()
        for name, members in layer_groups.items():
            if not isinstance(name, str) or not name:
                raise ValueError("layer names must be nonempty strings")
            if isinstance(members, str) or not members:
                raise ValueError(f"layer {name!r} must contain gradient tensor names")
            groups[name] = tuple(members)
            for member in members:
                if member not in arrays:
                    raise ValueError(f"unknown gradient tensor {member!r}")
                if member in assigned:
                    raise ValueError(f"gradient tensor {member!r} belongs to multiple groups")
                assigned.add(member)
        if assigned != set(arrays):
            raise ValueError("layer_groups must cover every gradient tensor")

    # Scale before squaring so finite but very large gradients do not overflow.
    scale = max((float(np.max(np.abs(value))) if value.size else 0.0) for value in arrays.values())
    if scale == 0.0:
        return {name: 0.0 for name in groups}
    norms = {
        name: math.sqrt(math.fsum(float(np.sum((arrays[member] / scale) ** 2)) for member in members))
        for name, members in groups.items()
    }
    total = math.fsum(norms.values())
    return {name: norm / total for name, norm in norms.items()}


def select_layers(
    importance: dict[str, float],
    threshold: float,
    fallback_top_k: int = 1,
) -> list[str]:
    """Select layers with importance strictly greater than threshold.

    If no score exceeds the threshold (including all-zero gradients), select
    the highest-scoring layer by default. This explicit nonempty fallback is
    an implementation policy beyond the paper's strict threshold rule.
    Ties are broken by layer name for reproducibility.
    """

    if not importance:
        raise ValueError("importance must contain at least one layer")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and in [0, 1]")
    if isinstance(fallback_top_k, bool) or not isinstance(fallback_top_k, int) or fallback_top_k < 1:
        raise ValueError("fallback_top_k must be a positive integer")
    for name, score in importance.items():
        if not isinstance(name, str) or not name:
            raise ValueError("layer names must be nonempty strings")
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("importance values must be finite and in [0, 1]")
    selected = sorted(name for name, score in importance.items() if score > threshold)
    if selected:
        return selected
    return [
        name
        for name, _ in sorted(importance.items(), key=lambda item: (-item[1], item[0]))[
            :fallback_top_k
        ]
    ]
