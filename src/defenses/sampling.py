"""Random anomaly-aware verification sampling with persistent recalibration."""

import math
from dataclasses import dataclass, field

import numpy as np

from src.defenses.randomness import SecureGenerator


@dataclass
class VerificationSampler:
    num_clients: int
    selected_clients_per_round: int
    forced_clients: set[int] = field(default_factory=set)
    pass_probability_decay: float = 0.60
    seed: int = 7
    probability_multipliers: dict[int, float] = field(default_factory=dict, init=False)
    _selection_calls: int = field(default=0, init=False, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.num_clients, bool) or not isinstance(self.num_clients, int) or self.num_clients < 1:
            raise ValueError("num_clients must be a positive integer")
        if (
            isinstance(self.selected_clients_per_round, bool)
            or not isinstance(self.selected_clients_per_round, int)
            or not 1 <= self.selected_clients_per_round <= self.num_clients
        ):
            raise ValueError("selected_clients_per_round must be between 1 and num_clients")
        if not math.isfinite(self.pass_probability_decay) or not 0.0 < self.pass_probability_decay <= 1.0:
            raise ValueError("pass_probability_decay must be in (0, 1]")
        self.forced_clients = set(self.forced_clients)
        for client_id in self.forced_clients:
            self._validate_client_id(client_id)
        self._rng = np.random.default_rng(self.seed)
        self.probability_multipliers = {client_id: 1.0 for client_id in range(self.num_clients)}

    def _validate_client_id(self, client_id: int) -> None:
        if isinstance(client_id, bool) or not isinstance(client_id, (int, np.integer)) or not 0 <= client_id < self.num_clients:
            raise ValueError("client IDs must be integers between 0 and num_clients - 1")

    def select(
        self,
        anomaly_scores: dict[int, float],
        *,
        round_index: int | None = None,
        rng: np.random.Generator | SecureGenerator | None = None,
    ) -> tuple[list[int], dict[int, float]]:
        """Sample without replacement, uniformly in round 1 and weighted later.

        Later draw weights are anomaly score times the persistent successful-
        verification multiplier. Returned probabilities are normalized initial
        draw weights, not marginal inclusion probabilities of this without-
        replacement sampler. Failed clients that are present in this round are
        always included, even when their count exceeds the configured budget.
        Omitted round_index counts successive calls starting at round 1.
        The seeded default supports reproducible experiments. Production audit
        challenges must supply a SecureGenerator so clients cannot predict them.
        """

        if round_index is None:
            round_index = self._selection_calls + 1
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
            raise ValueError("round_index must be a positive integer")
        generator = self._rng if rng is None else rng
        if not isinstance(generator, (np.random.Generator, SecureGenerator)):
            raise TypeError("rng must be a numpy.random.Generator or SecureGenerator")
        for client_id, score in anomaly_scores.items():
            self._validate_client_id(client_id)
            if not math.isfinite(score) or score < 0.0:
                raise ValueError("anomaly scores must be finite and non-negative")
        for client_id in self.forced_clients:
            self._validate_client_id(client_id)
        self._selection_calls = max(self._selection_calls + 1, round_index)
        if not anomaly_scores:
            return [], {}

        client_ids = sorted(anomaly_scores)
        if round_index == 1:
            weights = np.ones(len(client_ids), dtype=np.float64)
        else:
            # A small floor preserves eligibility when all scores are zero;
            # scaling the scores first avoids overflow for finite inputs.
            score_scale = max(max(anomaly_scores.values()), 1e-12)
            weights = np.asarray([
                max(anomaly_scores[client_id] / score_scale, 1e-12)
                * self.probability_multipliers[client_id]
                for client_id in client_ids
            ], dtype=np.float64)
        weights /= weights.sum()
        probabilities = dict(zip(client_ids, map(float, weights)))
        selected = self.forced_clients.intersection(client_ids)
        remaining_budget = max(0, min(self.selected_clients_per_round, len(client_ids)) - len(selected))
        candidates = [client_id for client_id in client_ids if client_id not in selected]
        if remaining_budget:
            candidate_weights = np.asarray([probabilities[client_id] for client_id in candidates])
            candidate_weights /= candidate_weights.sum()
            selected.update(int(client_id) for client_id in generator.choice(
                candidates, size=remaining_budget, replace=False, p=candidate_weights,
            ))
        return sorted(selected), probabilities

    def update_after_verification(self, results: dict[int, bool]) -> None:
        """Decay successful clients' future weights; force failures next round."""

        for client_id, passed in results.items():
            self._validate_client_id(client_id)
            if not isinstance(passed, (bool, np.bool_)):
                raise ValueError("verification results must be boolean")
        for client_id, passed in results.items():
            if passed:
                self.forced_clients.discard(client_id)
                self.probability_multipliers[client_id] = max(
                    self.probability_multipliers[client_id] * self.pass_probability_decay,
                    1e-12,
                )
            else:
                self.forced_clients.add(client_id)


def select_sample_ids(
    sample_count: int,
    requested_count: int,
    rng: np.random.Generator | SecureGenerator,
) -> list[int]:
    """Choose distinct local sample IDs; cap at dataset size.

    Use SecureGenerator for unpredictable server challenges and a seeded NumPy
    generator only when reproducible experimental sampling is intentional.
    """

    for name, value in (("sample_count", sample_count), ("requested_count", requested_count)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(rng, (np.random.Generator, SecureGenerator)):
        raise TypeError("rng must be a numpy.random.Generator or SecureGenerator")
    return sorted(int(sample_id) for sample_id in rng.choice(
        sample_count, size=min(sample_count, requested_count), replace=False,
    ))
