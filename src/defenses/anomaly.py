"""Anomaly scoring for client model updates."""

from dataclasses import dataclass, field

import numpy as np

@dataclass
class AnomalyTracker:
    num_clients: int
    decay: float
    scores: dict[int, float] = field(default_factory=dict)
    initialize_from_first_update: bool = False

    def __post_init__(self) -> None:
        for client_id in range(self.num_clients):
            self.scores.setdefault(client_id, 1e-6)

    def update(
        self,
        global_params: dict[str, np.ndarray],
        client_params: dict[int, dict[str, np.ndarray]],
        sample_counts: dict[int, int],
    ) -> dict[int, float]:
        deltas = {
            client_id: _flatten_delta(params, global_params)
            for client_id, params in client_params.items()
        }
        aggregate_delta = _weighted_delta(deltas, sample_counts)

        raw_scores = {}
        distances = {
            client_id: float(np.linalg.norm(delta - aggregate_delta))
            for client_id, delta in deltas.items()
        }
        max_distance = max(distances.values()) if distances else 1.0
        max_distance = max(max_distance, 1e-12)

        for client_id, delta in deltas.items():
            distance_score = distances[client_id] / max_distance
            cosine = _cosine_similarity(delta, aggregate_delta)
            direction_score = (1.0 - cosine) / 2.0
            raw_scores[client_id] = float(distance_score + direction_score)

        for client_id, raw_score in raw_scores.items():
            old_score = self.scores.get(client_id, 1e-6)
            self.scores[client_id] = float(raw_score if self.initialize_from_first_update
                                         else self.decay * old_score + (1.0 - self.decay) * raw_score)
        self.initialize_from_first_update = False

        return dict(self.scores)


def _flatten_delta(params: dict[str, np.ndarray], global_params: dict[str, np.ndarray]) -> np.ndarray:
    pieces = [(params[name] - global_params[name]).ravel() for name in sorted(params)]
    return np.concatenate(pieces)


def _weighted_delta(deltas: dict[int, np.ndarray], sample_counts: dict[int, int]) -> np.ndarray:
    total = sum(sample_counts.values())
    if total <= 0:
        raise ValueError("total sample count must be positive")
    result = np.zeros_like(next(iter(deltas.values())))
    for client_id, delta in deltas.items():
        result += delta * (sample_counts[client_id] / total)
    return result


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return 1.0
    return float(np.dot(a, b) / denom)
