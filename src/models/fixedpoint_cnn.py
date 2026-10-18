"""The integer CNN whose training arithmetic is constrained by the Nova circuit.

Version 2 deliberately fixes the architecture: a 4 x 4 grayscale image, one
3 x 3 valid convolution, ReLU, and a dense layer with two outputs.  Integer
values represent real values divided by 256. Forward and backward rescaling
uses mathematical floor division; SGD rounds to nearest, with ties away from
zero, at learning rate 1/16 to avoid directional rounding drift.
The loss is half the sum of squared output errors against a one-hot target;
the backward pass uses the usual straight-through rescale and ReLU rules.
This integer training algorithm matches the native proof circuit exactly.
Its traces contain private samples and must stay client
side; only the cryptographic proof and commitments belong in server messages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Iterable, Mapping, Sequence

import numpy as np


SCALE = 256
LEARNING_RATE_DENOMINATOR = 16
PARAMETER_COUNT = 20
VALUE_BOUND = 1 << 20
NUMERATOR_BOUND = 1 << 40
LAYER_INDICES = {"conv": tuple(range(10)), "fc": tuple(range(10, 20))}


@dataclass(frozen=True)
class StepTrace:
    """Private witness for one sample and the exact model before and after SGD."""

    step_index: int
    sample_id: int
    before_params: tuple[int, ...]
    input: tuple[int, ...]
    label: int
    conv_pre: tuple[int, ...]
    activations: tuple[int, ...]
    outputs: tuple[int, ...]
    errors: tuple[int, ...]
    grad_activations: tuple[int, ...]
    grad_conv: tuple[int, ...]
    gradients: tuple[int, ...]
    after_params: tuple[int, ...]

    @property
    def loss(self) -> float:
        return sum(error * error for error in self.errors) / (2 * SCALE * SCALE)

    def to_dict(self) -> dict:
        """Return JSON-compatible integers, without publishing this witness."""
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, value: Mapping) -> "StepTrace":
        fields = {}
        scalar_fields = {"step_index", "sample_id", "label"}
        for name in cls.__dataclass_fields__:
            item = value[name]
            fields[name] = _integer(item, name) if name in scalar_fields else tuple(
                _integer(v, name) for v in item
            )
        return cls(**fields)


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must contain integers")
    return int(value)


def _bounded(value: int, name: str, bound: int = VALUE_BOUND) -> int:
    if not -bound <= value < bound:
        raise ValueError(f"{name} exceeds the circuit signed range [-{bound}, {bound})")
    return value


def _vector(values: Iterable, length: int, name: str) -> tuple[int, ...]:
    result = tuple(_bounded(_integer(v, name), name) for v in values)
    if len(result) != length:
        raise ValueError(f"{name} must have {length} elements")
    return result


def _rescale(numerator: int, denominator: int = SCALE) -> int:
    _bounded(numerator, "intermediate numerator", NUMERATOR_BOUND)
    return _bounded(numerator // denominator, "rescaled value")


def _sgd_delta(gradient: int) -> int:
    """Round gradient/16 to nearest, with exact half ties away from zero.

    Work entirely with integers. In particular, equally small positive and
    negative gradients cause equally sized updates, including zero updates.
    The native v2 circuit constrains this same signed rounding relation.
    """
    _bounded(gradient, "SGD gradient")
    magnitude = (abs(gradient) + LEARNING_RATE_DENOMINATOR // 2) // LEARNING_RATE_DENOMINATOR
    return _bounded(-magnitude if gradient < 0 else magnitude, "SGD update")


def _patches(inputs: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(inputs[(row + kr) * 4 + col + kc] for kr in range(3) for kc in range(3))
        for row in range(2)
        for col in range(2)
    )


def _forward(params: Sequence[int], inputs: Sequence[int]):
    patches = _patches(inputs)
    conv_pre = tuple(
        _bounded(_rescale(sum(params[i] * patch[i] for i in range(9))) + params[9], "conv_pre")
        for patch in patches
    )
    activations = tuple(max(0, value) for value in conv_pre)
    outputs = tuple(
        _bounded(
            _rescale(sum(params[10 + 4 * j + k] * activations[k] for k in range(4)))
            + params[18 + j],
            "output",
        )
        for j in range(2)
    )
    return patches, conv_pre, activations, outputs


def compute_step(
    before_params: Iterable[int],
    inputs: Iterable[int],
    label: int,
    *,
    sample_id: int = 0,
    step_index: int = 0,
) -> StepTrace:
    """Compute the precise v2 arithmetic relation, using Python integer math.

    Parameter order is convolution weights (row major, 9), conv bias (1),
    dense weights (class major, 2 x 4), and dense biases (2).  Both layers
    always train; choosing layers for verification does not prune training.
    """
    params = _vector(before_params, PARAMETER_COUNT, "before_params")
    x = _vector(inputs, 16, "input")
    label = _integer(label, "label")
    sample_id = _integer(sample_id, "sample_id")
    step_index = _integer(step_index, "step_index")
    if label not in (0, 1):
        raise ValueError("label must be 0 or 1")
    if not 0 <= sample_id < (1 << 32) or not 0 <= step_index < (1 << 32):
        raise ValueError("sample_id and step_index must fit unsigned 32-bit integers")

    patches, conv_pre, activations, outputs = _forward(params, x)
    errors = tuple(
        _bounded(outputs[j] - (SCALE if j == label else 0), "error")
        for j in range(2)
    )
    grad_activations = tuple(
        _rescale(sum(errors[j] * params[10 + 4 * j + k] for j in range(2)))
        for k in range(4)
    )
    grad_conv = tuple(
        grad_activations[k] if conv_pre[k] > 0 else 0 for k in range(4)
    )
    conv_gradients = tuple(
        _rescale(sum(grad_conv[k] * patches[k][i] for k in range(4)))
        for i in range(9)
    ) + (_bounded(sum(grad_conv), "conv bias gradient"),)
    fc_gradients = tuple(
        _rescale(errors[j] * activations[k]) for j in range(2) for k in range(4)
    ) + errors
    gradients = conv_gradients + fc_gradients
    after = tuple(
        _bounded(param - _sgd_delta(gradient), "after_params")
        for param, gradient in zip(params, gradients)
    )
    return StepTrace(
        step_index=step_index,
        sample_id=sample_id,
        before_params=params,
        input=x,
        label=label,
        conv_pre=conv_pre,
        activations=activations,
        outputs=outputs,
        errors=errors,
        grad_activations=grad_activations,
        grad_conv=grad_conv,
        gradients=gradients,
        after_params=after,
    )


def validate_trace(trace: StepTrace | Mapping) -> bool:
    """Local diagnostic only; server acceptance must use the Nova verifier."""
    try:
        if not isinstance(trace, StepTrace):
            trace = StepTrace.from_dict(trace)
        expected = compute_step(
            trace.before_params,
            trace.input,
            trace.label,
            sample_id=trace.sample_id,
            step_index=trace.step_index,
        )
        # Tuple equality alone treats 1.0 as equal to 1; check strict types too.
        for name, value in asdict(trace).items():
            for item in value if isinstance(value, tuple) else (value,):
                _integer(item, name)
        return trace == expected
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def quantize_images(images: np.ndarray) -> np.ndarray:
    """Clip floating images to [-1, 1], then round ties to even at Q=256.

    Quantization is preprocessing, outside the proven relation.  Commit to
    these integer pixels before the server chooses its sample challenge.
    """
    values = np.asarray(images, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("images must contain finite values")
    return np.rint(np.clip(values, -1.0, 1.0) * SCALE).astype(np.int64)


class FixedPointCNN:
    """Deterministic trainable model matching the fixed Nova circuit v2."""

    image_size = 4
    kernel_size = 3
    num_classes = 2
    num_filters = 1
    scale = SCALE

    def __init__(self, seed: int = 7, params: Iterable[int] | None = None) -> None:
        if params is None:
            rng = np.random.default_rng(seed)
            initialized = rng.integers(-SCALE // 8, SCALE // 8 + 1, size=PARAMETER_COUNT)
            initialized[9] = SCALE // 8
            initialized[18:] = 0
            params = initialized
        self.set_flat_params(params)

    def get_flat_params(self) -> list[int]:
        return list(self._params)

    def set_flat_params(self, params: Iterable[int]) -> None:
        self._params = _vector(params, PARAMETER_COUNT, "params")

    def get_params(self) -> dict[str, np.ndarray]:
        params = np.asarray(self._params, dtype=np.int64)
        return {
            "conv_w": params[:9].reshape(1, 1, 3, 3).copy(),
            "conv_b": params[9:10].copy(),
            "fc_w": params[10:18].reshape(2, 4).T.copy(),
            "fc_b": params[18:20].copy(),
        }

    def set_params(self, params: Mapping[str, np.ndarray]) -> None:
        shapes = {"conv_w": (1, 1, 3, 3), "conv_b": (1,), "fc_w": (4, 2), "fc_b": (2,)}
        arrays = {name: np.asarray(params[name]) for name in shapes}
        if any(arrays[name].shape != shape for name, shape in shapes.items()):
            raise ValueError("parameter shapes do not match the fixed-point CNN v2")
        self.set_flat_params(
            list(arrays["conv_w"].flat)
            + list(arrays["conv_b"].flat)
            + list(arrays["fc_w"].T.flat)
            + list(arrays["fc_b"].flat)
        )

    def train_step(
        self, inputs: Iterable[int], label: int, *, sample_id: int = 0, step_index: int = 0
    ) -> StepTrace:
        values = np.asarray(inputs).reshape(-1)
        trace = compute_step(
            self._params, values, label, sample_id=sample_id, step_index=step_index
        )
        self._params = trace.after_params
        return trace

    def train(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        *,
        epochs: int = 1,
        rng: np.random.Generator | None = None,
    ) -> list[StepTrace]:
        """Run sample-wise SGD and retain private traces in actual step order."""
        images = _batch(images)
        labels = tuple(_integer(label, "label") for label in labels)
        epochs = _integer(epochs, "epochs")
        if epochs < 1 or len(images) != len(labels) or any(label not in (0, 1) for label in labels):
            raise ValueError("training needs matching images/labels, binary labels, and positive epochs")
        # Reject malformed input before taking any optimization step.
        images = tuple(_vector(image, 16, "input") for image in images)
        traces = []
        for _ in range(epochs):
            order = rng.permutation(len(images)) if rng is not None else range(len(images))
            for sample_id in order:
                traces.append(self.train_step(
                    images[sample_id], labels[sample_id],
                    sample_id=int(sample_id), step_index=len(traces),
                ))
        return traces

    def predict(self, images: np.ndarray) -> np.ndarray:
        outputs = [_forward(self._params, _vector(x, 16, "input"))[3] for x in _batch(images)]
        return np.asarray([0 if y[0] >= y[1] else 1 for y in outputs], dtype=np.int64)

    def evaluate(self, images: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
        images = _batch(images)
        labels = tuple(_integer(label, "label") for label in labels)
        if not len(images) or len(images) != len(labels) or any(label not in (0, 1) for label in labels):
            raise ValueError("evaluation needs nonempty images and matching binary labels")
        outputs = [_forward(self._params, _vector(x, 16, "input"))[3] for x in images]
        loss = sum(
            sum((values[j] - (SCALE if j == label else 0)) ** 2 for j in range(2))
            for values, label in zip(outputs, labels)
        ) / (2 * SCALE * SCALE * len(labels))
        correct = sum((0 if y[0] >= y[1] else 1) == label for y, label in zip(outputs, labels))
        return loss, correct / len(labels)


def _batch(images: np.ndarray) -> np.ndarray:
    values = np.asarray(images)
    if values.ndim < 2 or tuple(values.shape[1:]) not in ((16,), (4, 4), (1, 4, 4)):
        raise ValueError("images must have shape (N,16), (N,4,4), or (N,1,4,4)")
    return values.reshape(len(values), 16)
