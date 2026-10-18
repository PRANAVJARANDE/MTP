"""Small NumPy CNN used by the zkVFL prototype."""

from dataclasses import dataclass

import numpy as np


Params = dict[str, np.ndarray]


@dataclass
class NumpyCNN:
    image_size: int
    num_classes: int
    num_filters: int = 4
    kernel_size: int = 3
    seed: int = 7

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        conv_out = self.image_size - self.kernel_size + 1
        flat_dim = self.num_filters * conv_out * conv_out
        self.conv_w = rng.normal(
            loc=0.0,
            scale=0.08,
            size=(self.num_filters, 1, self.kernel_size, self.kernel_size),
        ).astype(np.float64)
        self.conv_b = np.zeros(self.num_filters, dtype=np.float64)
        self.fc_w = rng.normal(
            loc=0.0,
            scale=0.05,
            size=(flat_dim, self.num_classes),
        ).astype(np.float64)
        self.fc_b = np.zeros(self.num_classes, dtype=np.float64)

    def get_params(self) -> Params:
        return {
            "conv_w": self.conv_w.copy(),
            "conv_b": self.conv_b.copy(),
            "fc_w": self.fc_w.copy(),
            "fc_b": self.fc_b.copy(),
        }

    def set_params(self, params: Params) -> None:
        self.conv_w = params["conv_w"].copy()
        self.conv_b = params["conv_b"].copy()
        self.fc_w = params["fc_w"].copy()
        self.fc_b = params["fc_b"].copy()

    def loss_and_gradients(self, x: np.ndarray, y: np.ndarray) -> tuple[float, Params]:
        logits, cache = self._forward(x)
        probabilities = _softmax(logits)
        batch_size = x.shape[0]
        loss = -np.log(probabilities[np.arange(batch_size), y] + 1e-12).mean()

        grad_logits = probabilities
        grad_logits[np.arange(batch_size), y] -= 1.0
        grad_logits /= batch_size

        relu_flat = cache["relu"].reshape(batch_size, -1)
        grad_fc_w = relu_flat.T @ grad_logits
        grad_fc_b = grad_logits.sum(axis=0)

        grad_relu_flat = grad_logits @ self.fc_w.T
        grad_relu = grad_relu_flat.reshape(cache["relu"].shape)
        grad_conv = grad_relu * (cache["conv"] > 0)

        grad_conv_w = np.zeros_like(self.conv_w)
        grad_conv_b = grad_conv.sum(axis=(0, 2, 3))

        out_h = grad_conv.shape[2]
        out_w = grad_conv.shape[3]
        for n in range(batch_size):
            for f in range(self.num_filters):
                for i in range(out_h):
                    for j in range(out_w):
                        region = x[n, :, i : i + self.kernel_size, j : j + self.kernel_size]
                        grad_conv_w[f] += grad_conv[n, f, i, j] * region

        gradients = {
            "conv_w": grad_conv_w,
            "conv_b": grad_conv_b,
            "fc_w": grad_fc_w,
            "fc_b": grad_fc_b,
        }
        return float(loss), gradients

    def apply_gradients(self, gradients: Params, learning_rate: float) -> None:
        self.conv_w -= learning_rate * gradients["conv_w"]
        self.conv_b -= learning_rate * gradients["conv_b"]
        self.fc_w -= learning_rate * gradients["fc_w"]
        self.fc_b -= learning_rate * gradients["fc_b"]

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self._forward(x)
        return np.argmax(logits, axis=1)

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        loss, _ = self.loss_and_gradients(x, y)
        accuracy = float(np.mean(self.predict(x) == y))
        return loss, accuracy

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        batch_size = x.shape[0]
        out_h = self.image_size - self.kernel_size + 1
        out_w = out_h
        conv = np.zeros((batch_size, self.num_filters, out_h, out_w), dtype=np.float64)

        for n in range(batch_size):
            for f in range(self.num_filters):
                for i in range(out_h):
                    for j in range(out_w):
                        region = x[n, :, i : i + self.kernel_size, j : j + self.kernel_size]
                        conv[n, f, i, j] = np.sum(region * self.conv_w[f]) + self.conv_b[f]

        relu = np.maximum(conv, 0.0)
        logits = relu.reshape(batch_size, -1) @ self.fc_w + self.fc_b
        return logits, {"conv": conv, "relu": relu}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)
