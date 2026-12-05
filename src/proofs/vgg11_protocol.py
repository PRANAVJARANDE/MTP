"""Commit-before-challenge audits for the fixed-point compact VGG11.

Training may stream checkpoints directly into bounded commitment batches. Only
salts, commitments and the public sample schedule remain in memory. A client
can deterministically replay selected steps after the server's challenge.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import secrets
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from src.models.vgg11_fixedpoint import PARAMETER_COUNT, VALUE_BOUND, VGGStepTrace as StepTrace, PROFILE, LAYER_INDICES
from src.proofs.cifar_nova import CifarNovaBackend, MAX_AUDIT_STEPS, context_scalar
from src.models.classifier_calibration import CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE


COMMIT_BATCH_SIZE = 64
LAYERS = tuple(LAYER_INDICES)


def _salt() -> str:
    return str(secrets.randbits(128))


def _bounded_integer(value: object) -> bool:
    return (
        not isinstance(value, (bool, np.bool_)) and isinstance(value, Integral)
        and -VALUE_BOUND <= int(value) < VALUE_BOUND
    )


def _parameters(values: Sequence[int]) -> tuple[int, ...]:
    result = tuple(values)
    if len(result) != PARAMETER_COUNT:
        raise ValueError("wrong model parameter count")
    if any(not _bounded_integer(value) for value in result):
        raise ValueError("model parameters must be bounded integers")
    return tuple(int(value) for value in result)


def training_schedule(sample_count: int, epochs: int, seed: int) -> tuple[int, ...]:
    if type(sample_count) is not int or sample_count <= 0 or type(epochs) is not int or epochs <= 0:
        raise ValueError("sample_count and epochs must be positive integers")
    rng = np.random.default_rng(seed)
    return tuple(int(index) for _ in range(epochs) for index in rng.permutation(sample_count))


@dataclass(frozen=True)
class DatasetRegistration:
    client_id: int
    commitments: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "commitments", tuple(self.commitments))

    @property
    def sample_count(self) -> int:
        return len(self.commitments)


@dataclass(frozen=True)
class RoundSubmission:
    """Public record frozen before the server selects any audit steps."""

    client_id: int
    round_index: int
    final_params: tuple[int, ...]
    checkpoints: tuple[str, ...]
    sample_order: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in ("final_params", "checkpoints", "sample_order"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass
class ClientPrivateState:
    """Client-only openings and optional deterministic witness replay callback.

    Never serialize this object into an exported proof or server record. The
    callback receives requested step indices and must return traces in exactly
    that order. The protocol checks its result before constructing openings.
    """

    registration: DatasetRegistration
    data_salts: tuple[str, ...]
    traces: tuple[StepTrace, ...] = ()
    checkpoint_salts: tuple[str, ...] = ()
    trace_provider: Callable[[Sequence[int]], list[StepTrace]] | None = None

    def proof_witnesses(self, step_indices: Sequence[int]) -> list[dict[str, Any]]:
        indices = tuple(step_indices)
        step_count = len(self.checkpoint_salts) - 1
        if not indices or len(indices) > MAX_AUDIT_STEPS or any(
            type(index) is not int or not 0 <= index < step_count for index in indices
        ) or len(set(indices)) != len(indices):
            raise ValueError("select distinct committed training step indices")
        if self.trace_provider is not None:
            traces = tuple(self.trace_provider(indices))
        elif self.traces:
            traces = tuple(self.traces[index] for index in indices)
        else:
            raise ValueError("training traces were streamed; configure trace_provider for deterministic replay")
        if len(traces) != len(indices) or any(
            trace.step_index != index or type(trace.sample_id) is not int
            or not 0 <= trace.sample_id < self.registration.sample_count
            for trace, index in zip(traces, indices)
        ):
            raise ValueError("trace_provider returned the wrong training steps")
        return [{
            "trace": trace.to_dict(),
            "data_salt": self.data_salts[trace.sample_id],
            "before_salt": self.checkpoint_salts[index],
            "after_salt": self.checkpoint_salts[index + 1],
        } for trace, index in zip(traces, indices)]


def register_dataset(
    backend: CifarNovaBackend, client_id: int, images: np.ndarray, labels: np.ndarray,
) -> ClientPrivateState:
    if backend.profile not in (PROFILE, CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE):
        raise ValueError('VGG11 data require the negotiated VGG11 proof profile')
    image_array = np.asarray(images)
    label_array = np.asarray(labels)
    if image_array.ndim < 2 or label_array.ndim != 1 or not len(label_array) or len(image_array) != len(label_array):
        raise ValueError("a nonempty client dataset with matching one-dimensional labels is required")
    if image_array.shape[1:] not in ((3072,), (3, 32, 32)):
        raise ValueError("registered images must contain 3x32x32 integer RGB pixels in channel-first order")
    if image_array.dtype.kind not in "iu" or label_array.dtype.kind not in "iu":
        raise ValueError("registered images and labels must be integers")
    if np.any(image_array < -VALUE_BOUND) or np.any(image_array >= VALUE_BOUND):
        raise ValueError("registered pixels exceed the circuit signed range")
    if np.any(label_array < 0) or np.any(label_array >= 10):
        raise ValueError("registered labels must be CIFAR-10 class IDs in [0, 10)")
    if type(client_id) is not int or client_id < 0:
        raise ValueError("client_id must be a nonnegative integer")
    salts = tuple(_salt() for _ in label_array)
    commitments: list[str] = []
    for start in range(0, len(label_array), COMMIT_BATCH_SIZE):
        commitments.extend(backend.commit_batch([{
            "domain": "data", "salt": salts[index],
            "values": [index] + [int(value) for value in image_array[index].reshape(-1)] + [int(label_array[index])],
        } for index in range(start, min(start + COMMIT_BATCH_SIZE, len(label_array)))]))
    return ClientPrivateState(DatasetRegistration(client_id, tuple(commitments)), salts)


def commit_training(
    backend: CifarNovaBackend, private: ClientPrivateState,
    round_index: int, traces: Iterable[StepTrace], *,
    expected_steps: int | None = None, retain_traces: bool = False,
) -> RoundSubmission:
    """Freeze a continuous trace without retaining all CNN arithmetic witnesses.

    Generators must provide ``expected_steps`` so the final public boundary uses
    salt zero. A failed stream never replaces the client's previous openings.
    """
    if expected_steps is None:
        if not hasattr(traces, "__len__"):
            raise ValueError("streamed training traces require expected_steps")
        expected_steps = len(traces)  # type: ignore[arg-type]
    if type(expected_steps) is not int or expected_steps <= 0:
        raise ValueError("a training submission must contain at least one step")
    if type(round_index) is not int or round_index < 0:
        raise ValueError("round_index must be a nonnegative integer")
    salts = ["0"]
    commitments: list[str] = []
    pending: list[dict[str, Any]] = []
    retained: list[StepTrace] = []
    sample_order: list[int] = []
    last_params: tuple[int, ...] | None = None

    def append_checkpoint(index: int, params: tuple[int, ...], salt: str) -> None:
        pending.append({"domain": "checkpoint", "salt": salt, "values": [index] + list(params)})
        if len(pending) == COMMIT_BATCH_SIZE:
            commitments.extend(backend.commit_batch(pending))
            pending.clear()

    for index, trace in enumerate(traces):
        if index >= expected_steps:
            raise ValueError("training stream contains more than expected_steps")
        if type(trace.step_index) is not int or trace.step_index != index or type(trace.sample_id) is not int or not 0 <= trace.sample_id < private.registration.sample_count:
            raise ValueError("invalid training step or sample index")
        before = _parameters(trace.before_params)
        after = _parameters(trace.after_params)
        if index == 0:
            append_checkpoint(0, before, "0")
        elif last_params != before:
            raise ValueError("training checkpoints must form one continuous trace")
        salt = "0" if index + 1 == expected_steps else _salt()
        salts.append(salt)
        append_checkpoint(index + 1, after, salt)
        sample_order.append(trace.sample_id)
        if retain_traces:
            retained.append(trace)
        last_params = after
    if len(sample_order) != expected_steps or last_params is None:
        raise ValueError("training stream contains fewer than expected_steps")
    if pending:
        commitments.extend(backend.commit_batch(pending))
    private.traces = tuple(retained)
    private.checkpoint_salts = tuple(salts)
    return RoundSubmission(
        client_id=private.registration.client_id, round_index=round_index,
        final_params=last_params, checkpoints=tuple(commitments), sample_order=tuple(sample_order),
    )


def make_challenge(
    backend: CifarNovaBackend, registration: DatasetRegistration,
    submission: RoundSubmission, *, global_params: Sequence[int],
    round_index: int, expected_schedule: Sequence[int],
    selected_layers: Sequence[str], selected_samples: Sequence[int],
    rng: np.random.Generator, nonce: str | None = None,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Build the verifier's statement solely from independently frozen records."""
    if submission.client_id != registration.client_id or submission.round_index != round_index:
        raise ValueError("submission client or round does not match server records")
    if tuple(expected_schedule) != submission.sample_order or not submission.sample_order:
        raise ValueError("submission does not follow the assigned training schedule")
    initial = _parameters(global_params)
    final = _parameters(submission.final_params)
    count, n = len(submission.sample_order), registration.sample_count
    if not n or count % n or any(
        type(sample) is not int or not 0 <= sample < n for sample in submission.sample_order
    ) or any(sorted(submission.sample_order[start:start + n]) != list(range(n))
             for start in range(0, count, n)):
        raise ValueError("the assigned schedule must visit each sample once per epoch")
    if len(submission.checkpoints) != count + 1:
        raise ValueError("wrong number of checkpoint commitments")
    boundaries = backend.commit_batch([
        {"domain": "checkpoint", "salt": "0", "values": [0] + list(initial)},
        {"domain": "checkpoint", "salt": "0", "values": [count] + list(final)},
    ])
    if boundaries != (submission.checkpoints[0], submission.checkpoints[-1]):
        raise ValueError("checkpoint boundaries do not match the global and submitted models")
    layers, samples = tuple(selected_layers), tuple(selected_samples)
    if not layers or len(set(layers)) != len(layers) or set(layers) - set(LAYERS):
        raise ValueError("select a nonempty subset of the eleven VGG11 layers")
    if not 1 <= len(samples) <= MAX_AUDIT_STEPS or len(set(samples)) != len(samples) or any(
        type(sample) is not int or not 0 <= sample < n for sample in samples
    ):
        raise ValueError(f"select 1 to {MAX_AUDIT_STEPS} distinct registered sample IDs")
    if nonce is not None and (not isinstance(nonce, str) or not nonce):
        raise ValueError("nonce must be a nonempty string")
    step_indices = tuple(int(rng.choice([
        index for index, sample in enumerate(submission.sample_order) if sample == selected
    ])) for selected in samples)
    queue = [{
        "sample_id": submission.sample_order[index], "step_index": index,
        "data_commit": registration.commitments[submission.sample_order[index]],
        "before_commit": submission.checkpoints[index], "after_commit": submission.checkpoints[index + 1],
    } for index in step_indices]
    public_context = {
        "profile": getattr(backend, "profile", PROFILE), "client_id": registration.client_id,
        "round_index": round_index, "nonce": nonce or secrets.token_hex(16),
        "global_params": initial, "final_params": final,
        "data_commitments": registration.commitments, "checkpoints": submission.checkpoints,
        "sample_order": submission.sample_order, "selected_layers": layers, "queue": queue,
    }
    result = {
        "context": context_scalar(public_context, profile=public_context["profile"]),
        "masks": [layer in layers for layer in LAYERS], "queue": queue,
    }
    result["circuit_profile"] = public_context["profile"]
    return result, step_indices
