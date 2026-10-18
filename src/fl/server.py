"""Federated server for Phase 2 vanilla FL."""

from dataclasses import dataclass

import numpy as np

from src.config.experiment_config import ExperimentConfig
from src.fl.aggregation import fedavg
from src.fl.client import ClientUpdate, FederatedClient
from src.models.softmax_regression import SoftmaxRegression


@dataclass(frozen=True)
class RoundResult:
    round_index: int
    train_loss: float
    test_loss: float
    test_accuracy: float


class FederatedServer:
    def __init__(
        self,
        clients: list[FederatedClient],
        test_x: np.ndarray,
        test_y: np.ndarray,
        config: ExperimentConfig,
    ) -> None:
        if not clients:
            raise ValueError("at least one client is required")

        self.clients = clients
        self.test_x = test_x
        self.test_y = test_y
        self.config = config
        self.global_model = SoftmaxRegression(
            num_features=config.num_features,
            num_classes=config.num_classes,
            seed=config.seed,
        )

    def run_round(self, round_index: int) -> RoundResult:
        global_params = self.global_model.get_params()
        updates = [
            client.train(
                global_params=global_params,
                local_epochs=self.config.local_epochs,
                batch_size=self.config.batch_size,
                learning_rate=self.config.learning_rate,
                seed=self.config.seed + round_index * 1000,
            )
            for client in self.clients
        ]
        self._aggregate(updates)

        train_loss = _weighted_average(
            [update.average_train_loss for update in updates],
            [update.sample_count for update in updates],
        )
        test_loss, test_accuracy = self.global_model.evaluate(self.test_x, self.test_y)

        return RoundResult(
            round_index=round_index,
            train_loss=train_loss,
            test_loss=test_loss,
            test_accuracy=test_accuracy,
        )

    def evaluate_initial_model(self) -> tuple[float, float]:
        return self.global_model.evaluate(self.test_x, self.test_y)

    def _aggregate(self, updates: list[ClientUpdate]) -> None:
        averaged_params = fedavg(
            [update.params for update in updates],
            [update.sample_count for update in updates],
        )
        self.global_model.set_params(averaged_params)


def _weighted_average(values: list[float], weights: list[int]) -> float:
    total_weight = sum(weights)
    return float(sum(value * weight for value, weight in zip(values, weights)) / total_weight)
