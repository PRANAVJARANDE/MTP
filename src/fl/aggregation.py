"""FedAvg aggregation."""

import numpy as np

from src.models.softmax_regression import Params


def fedavg(param_sets: list[Params], sample_counts: list[int]) -> Params:
    """Weighted average of client model parameters."""

    if not param_sets:
        raise ValueError("param_sets cannot be empty")
    if len(param_sets) != len(sample_counts):
        raise ValueError("param_sets and sample_counts must have the same length")

    total_samples = sum(sample_counts)
    if total_samples <= 0:
        raise ValueError("total sample count must be positive")

    averaged: Params = {}
    for name in param_sets[0]:
        accumulator = np.zeros_like(param_sets[0][name])
        for params, sample_count in zip(param_sets, sample_counts):
            accumulator += params[name] * (sample_count / total_samples)
        averaged[name] = accumulator

    return averaged
