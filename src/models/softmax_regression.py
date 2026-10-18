"""Small NumPy softmax regression model for Phase 2."""

from dataclasses import dataclass

import numpy as np


Params = dict[str, np.ndarray]


@dataclass
class SoftmaxRegression:
    num_features: int
    num_classes: int
    seed: int = 42

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.weights = rng.normal(
            loc=0.0,
            scale=0.01,
            size=(self.num_features, self.num_classes),
        ).astype(np.float64)
        self.bias = np.zeros(self.num_classes, dtype=np.float64)

    def get_params(self) -> Params:
        return {
            "weights": self.weights.copy(),
            "bias": self.bias.copy(),
        }

    def set_params(self, params: Params) -> None:
        self.weights = params["weights"].copy()
        self.bias = params["bias"].copy()

    def logits(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weights + self.bias

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = self.logits(x)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    def loss_and_gradients(self, x: np.ndarray, y: np.ndarray) -> tuple[float, Params]:
        probabilities = self.predict_proba(x)
        sample_count = x.shape[0]

        loss = -np.log(probabilities[np.arange(sample_count), y] + 1e-12).mean()

        grad_logits = probabilities
        grad_logits[np.arange(sample_count), y] -= 1.0
        grad_logits /= sample_count

        gradients = {
            "weights": x.T @ grad_logits,
            "bias": grad_logits.sum(axis=0),
        }
        return float(loss), gradients

    def apply_gradients(self, gradients: Params, learning_rate: float) -> None:
        self.weights -= learning_rate * gradients["weights"]
        self.bias -= learning_rate * gradients["bias"]

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        loss, _ = self.loss_and_gradients(x, y)
        accuracy = float(np.mean(self.predict(x) == y))
        return loss, accuracy
