"""Native integer training with Poseidon commitments and bounded witness replay."""

import secrets

from src.models.vgg11_fixedpoint import VGGStepTrace
from src.models.classifier_calibration import CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE, CalibrationStepTrace
from src.proofs.nova import ProofGenerationError
from src.proofs.vgg11_protocol import ClientPrivateState, DatasetRegistration, RoundSubmission


def training_call(backend, operation, **values):
    result = backend._call(dict(op=operation, training=values))
    if "error" in result:
        raise ProofGenerationError(f"{operation}: {result['error']}")
    return result


def register_native(backend, client_id, images, labels, *, evaluation=False):
    """Register images in bounded batches without retaining JSON copies."""
    salts = tuple(str(secrets.randbits(128)) for _ in labels)
    commitments = []
    training_call(backend, "drop_training", client_id=client_id)
    for start in range(0, len(labels), 64):
        end = min(start + 64, len(labels))
        response = training_call(
            backend, "register_evaluation" if evaluation else "register_training",
            client_id=client_id, images=images[start:end].tolist(),
            labels=labels[start:end].tolist(), data_salts=list(salts[start:end]),
        )
        commitments.extend(response["commitments"])
    if evaluation:
        return None
    if len(commitments) != len(labels):
        raise ProofGenerationError("native dataset registration has the wrong commitment count")
    return ClientPrivateState(DatasetRegistration(client_id, tuple(commitments)), salts)


def train_native(backend, private, initial, schedule, round_index, *, prototypes=False):
    salts = ("0",) + tuple(str(secrets.randbits(128)) for _ in schedule[1:]) + ("0",)
    response = training_call(
        backend, "train_committed", client_id=private.registration.client_id,
        params=list(initial), schedule=list(schedule), checkpoint_salts=list(salts),
        prototypes=prototypes,
    )
    if len(response["checkpoints"]) != len(schedule) + 1:
        raise ProofGenerationError("wrong committed checkpoint count")
    private.checkpoint_salts = salts

    def replay(indices):
        result = training_call(backend, "replay_training", client_id=private.registration.client_id, step_indices=list(indices))
        trace_type = CalibrationStepTrace if backend.profile in (CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE) else VGGStepTrace
        return [trace_type.from_dict(trace) for trace in result["traces"]]

    private.trace_provider = replay
    submission = RoundSubmission(
        private.registration.client_id, round_index, tuple(response["final_params"]),
        tuple(response["checkpoints"]), tuple(schedule),
    )
    return submission, response


def evaluate_native(backend, client_id, params):
    return training_call(backend, "evaluate_images", client_id=client_id, params=[int(value) for value in params])
