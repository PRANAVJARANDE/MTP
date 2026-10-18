"""Free-rider attack update generators."""

import numpy as np

from src.models.numpy_cnn import Params


def generate_free_rider_update(
    attack_type: str,
    global_params: Params,
    previous_global_params: Params | None,
    round_index: int,
    rng: np.random.Generator,
    noise_scale: float = 0.035,
) -> Params:
    if attack_type == "simple":
        return _simple_attack(global_params, rng, noise_scale)
    if attack_type == "delta":
        return _delta_attack(global_params, previous_global_params, rng, noise_scale)
    if attack_type == "disguised":
        return _disguised_attack(global_params, round_index, rng, noise_scale)
    raise ValueError(f"unsupported attack type: {attack_type}")


def _simple_attack(params: Params, rng: np.random.Generator, noise_scale: float) -> Params:
    return {
        name: value + rng.normal(0.0, noise_scale, size=value.shape)
        for name, value in params.items()
    }


def _delta_attack(
    params: Params,
    previous_params: Params | None,
    rng: np.random.Generator,
    noise_scale: float,
) -> Params:
    if previous_params is None:
        return _simple_attack(params, rng, noise_scale)
    attacked = {}
    for name, value in params.items():
        trend = value - previous_params[name]
        attacked[name] = value + trend + rng.normal(0.0, noise_scale, size=value.shape)
    return attacked


def _disguised_attack(
    params: Params,
    round_index: int,
    rng: np.random.Generator,
    noise_scale: float,
) -> Params:
    phase = 0.6 + 0.4 * np.sin(round_index / 2.0)
    return {
        name: value + rng.normal(0.0, noise_scale * phase, size=value.shape)
        for name, value in params.items()
    }
