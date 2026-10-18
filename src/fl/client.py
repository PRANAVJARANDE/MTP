"""Federated client for vanilla local training."""

from dataclasses import dataclass

import numpy as np

from src.data.partitions import ClientDataset
from src.models.softmax_regression import Params, SoftmaxRegression


@dataclass(frozen=True)
class ClientUpdate:
    client_id: int
    params: Params
    sample_count: int
    average_train_loss: float


class FederatedClient:
    def __init__(
        self,
        dataset: ClientDataset,
        num_features: int,
        num_classes: int,
        seed: int,
    ) -> None:
        self.dataset = dataset
        self.model = SoftmaxRegression(
            num_features=num_features,
            num_classes=num_classes,
            seed=seed + dataset.client_id,
        )

    @property
    def client_id(self) -> int:
        return self.dataset.client_id

    @property
    def sample_count(self) -> int:
        return self.dataset.sample_count

    def train(
        self,
        global_params: Params,
        local_epochs: int,
        batch_size: int,
        learning_rate: float,
        seed: int,
    ) -> ClientUpdate:
        self.model.set_params(global_params)
        rng = np.random.default_rng(seed + self.client_id)
        losses: list[float] = []

        for _ in range(local_epochs):
            indices = rng.permutation(self.sample_count)
            for start in range(0, self.sample_count, batch_size):
                batch_indices = indices[start : start + batch_size]
                x_batch = self.dataset.x[batch_indices]
                y_batch = self.dataset.y[batch_indices]
                loss, gradients = self.model.loss_and_gradients(x_batch, y_batch)
                self.model.apply_gradients(gradients, learning_rate)
                losses.append(loss)

        average_loss = float(np.mean(losses)) if losses else 0.0
        return ClientUpdate(
            client_id=self.client_id,
            params=self.model.get_params(),
            sample_count=self.sample_count,
            average_train_loss=average_loss,
        )
