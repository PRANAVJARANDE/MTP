"""Commit-before-challenge protocol for sampled CNN training audits.

The server keeps commitments, public models and a public training schedule.
Samples, checkpoint values, salts and arithmetic witnesses stay client-side.
Commitment vectors are deliberately explicit for this small research profile;
they are not described as a succinct Merkle proof or a recursive proof.
"""

from __future__ import annotations

from dataclasses import dataclass
import secrets
from numbers import Integral
from typing import Any, Sequence

import numpy as np

from src.models.fixedpoint_cnn import PARAMETER_COUNT, VALUE_BOUND, StepTrace
from src.proofs.nova import NovaBackend, PROFILE, context_scalar


def _salt() -> str:
    return str(secrets.randbits(128))


def training_schedule(sample_count: int, epochs: int, seed: int) -> tuple[int, ...]:
    rng = np.random.default_rng(seed)
    return tuple(int(i) for _ in range(epochs) for i in rng.permutation(sample_count))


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
    """The public portion of a client's submission, frozen before sampling."""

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
    """Private state owned by one client. Never serialize into a proof."""

    registration: DatasetRegistration
    data_salts: tuple[str, ...]
    traces: tuple[StepTrace, ...] = ()
    checkpoint_salts: tuple[str, ...] = ()

    def proof_witnesses(self, step_indices: Sequence[int]) -> list[dict[str, Any]]:
        return [{
            "trace": self.traces[index].to_dict(),
            "data_salt": self.data_salts[self.traces[index].sample_id],
            "before_salt": self.checkpoint_salts[index],
            "after_salt": self.checkpoint_salts[index + 1],
        } for index in step_indices]


def register_dataset(
    backend: NovaBackend, client_id: int, images: np.ndarray, labels: np.ndarray,
) -> ClientPrivateState:
    if not len(labels) or len(images) != len(labels):
        raise ValueError("a nonempty client dataset with matching labels is required")
    image_array = np.asarray(images)
    if image_array.shape[1:] not in ((16,), (4, 4), (1, 4, 4)):
        raise ValueError("registered images must contain 4x4 grayscale integer pixels")
    values = list(image_array.flat) + list(labels)
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in values):
        raise ValueError("registered images and labels must be integers")
    if any(not -VALUE_BOUND <= int(x) < VALUE_BOUND for x in image_array.flat):
        raise ValueError("registered pixels exceed the circuit signed range")
    if any(int(label) not in (0, 1) for label in labels):
        raise ValueError("registered labels must be binary")
    salts = tuple(_salt() for _ in labels)
    commitments = backend.commit_batch([{
        "domain": "data", "salt": salts[index],
        "values": [index] + [int(x) for x in images[index].reshape(-1)] + [int(label)],
    } for index, label in enumerate(labels)])
    return ClientPrivateState(DatasetRegistration(client_id, commitments), salts)


def commit_training(
    backend: NovaBackend, private: ClientPrivateState,
    round_index: int, traces: Sequence[StepTrace],
) -> RoundSubmission:
    if not traces:
        raise ValueError("a training submission must contain at least one step")
    for index, trace in enumerate(traces):
        if trace.step_index != index or not 0 <= trace.sample_id < private.registration.sample_count:
            raise ValueError("invalid training step or sample index")
        if index and traces[index - 1].after_params != trace.before_params:
            raise ValueError("training checkpoints must form one continuous trace")
    checkpoints = (traces[0].before_params,) + tuple(trace.after_params for trace in traces)
    # Boundary models are public. Interior checkpoint and data salts stay secret.
    salts = ("0",) + tuple(_salt() for _ in range(len(traces) - 1)) + ("0",)
    commitments = backend.commit_batch([{
        "domain": "checkpoint", "salt": salts[index],
        "values": [index] + list(params),
    } for index, params in enumerate(checkpoints)])
    private.traces = tuple(traces)
    private.checkpoint_salts = salts
    return RoundSubmission(
        client_id=private.registration.client_id,
        round_index=round_index,
        final_params=tuple(traces[-1].after_params),
        checkpoints=commitments,
        sample_order=tuple(trace.sample_id for trace in traces),
    )


def make_challenge(
    backend: NovaBackend, registration: DatasetRegistration,
    submission: RoundSubmission, *, global_params: Sequence[int],
    round_index: int, expected_schedule: Sequence[int],
    selected_layers: Sequence[str], selected_samples: Sequence[int],
    rng: np.random.Generator, nonce: str | None = None,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Construct the server's statement from its previously frozen records.

    No statement from a returned proof is used by verification. Check boundary
    commitments before selecting witness openings, so a proof about a different
    model or a substituted trace cannot authenticate this submitted update.
    """
    if submission.client_id != registration.client_id or submission.round_index != round_index:
        raise ValueError("submission client or round does not match server records")
    if tuple(expected_schedule) != submission.sample_order or not submission.sample_order:
        raise ValueError("submission does not follow the assigned training schedule")
    if len(submission.final_params) != PARAMETER_COUNT or len(global_params) != PARAMETER_COUNT:
        raise ValueError("wrong model parameter count")
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral)
           or not -VALUE_BOUND <= int(x) < VALUE_BOUND
           for x in tuple(global_params) + submission.final_params):
        raise ValueError("model parameters must be bounded integers")
    count = len(submission.sample_order)
    n = registration.sample_count
    if not n or count % n or any(
        type(x) is not int or not 0 <= x < n for x in submission.sample_order
    ) or any(sorted(submission.sample_order[start:start + n]) != list(range(n))
             for start in range(0, count, n)):
        raise ValueError("the assigned schedule must visit each sample once per epoch")
    if len(submission.checkpoints) != count + 1:
        raise ValueError("wrong number of checkpoint commitments")
    boundaries = backend.commit_batch([
        {"domain": "checkpoint", "salt": "0", "values": [0] + list(global_params)},
        {"domain": "checkpoint", "salt": "0", "values": [count] + list(submission.final_params)},
    ])
    if boundaries != (submission.checkpoints[0], submission.checkpoints[-1]):
        raise ValueError("checkpoint boundaries do not match the global and submitted models")
    layers = tuple(selected_layers)
    samples = tuple(selected_samples)
    if not layers or len(set(layers)) != len(layers) or set(layers) - {"conv", "fc"}:
        raise ValueError("select a nonempty subset of conv and fc")
    if not samples or len(set(samples)) != len(samples) or any(
        type(i) is not int or not 0 <= i < registration.sample_count for i in samples
    ):
        raise ValueError("select distinct registered sample IDs")
    # Multiple epochs may contain several occurrences; audit a random one.
    step_indices = tuple(int(rng.choice([
        index for index, sample in enumerate(submission.sample_order) if sample == sample_id
    ])) for sample_id in samples)
    queue = [{
        "sample_id": submission.sample_order[index], "step_index": index,
        "data_commit": registration.commitments[submission.sample_order[index]],
        "before_commit": submission.checkpoints[index],
        "after_commit": submission.checkpoints[index + 1],
    } for index in step_indices]
    public_context = {
        "profile": PROFILE, "client_id": registration.client_id,
        "round_index": round_index, "nonce": nonce or secrets.token_hex(16),
        "global_params": list(global_params), "final_params": list(submission.final_params),
        "data_commitments": registration.commitments,
        "checkpoints": submission.checkpoints, "sample_order": submission.sample_order,
        "selected_layers": layers,
        "queue": queue,
    }
    return {
        "context": context_scalar(public_context),
        "masks": ["conv" in layers, "fc" in layers], "queue": queue,
    }, step_indices
