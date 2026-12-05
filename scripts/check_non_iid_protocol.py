"""Exercise real two-step proofs and rejection of changed statements/updates."""

from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.experiments.artifacts import write_json
from src.models.classifier_calibration import CalibratedClassifier, HEAD_START
from src.models.vgg11_fixedpoint import CifarCompactVGG11, SCALE
from src.proofs.cifar_nova import CifarNovaBackend
from src.proofs.committed_training import register_native, train_native
from src.proofs.vgg11_protocol import make_challenge


def main():
    root = Path("outputs/non_iid_comparison/validation")
    measurements = []
    rng = np.random.default_rng(17)
    for model_type in (CifarCompactVGG11, CalibratedClassifier):
        with CifarNovaBackend(profile=model_type.profile) as backend:
            x = rng.integers(-SCALE // 2, SCALE // 2, (3, 3072), dtype=np.int64)
            if model_type is CalibratedClassifier:
                x[:, 16:] = 0
            y = np.asarray([0, 1, 2], dtype=np.int64)
            private = register_native(backend, 0, x, y)
            initial = model_type(7).get_flat_params()
            submission, _ = train_native(backend, private, initial, (0, 1, 2), 1)
            expected, steps = make_challenge(backend, private.registration, submission, global_params=initial,
                round_index=1, expected_schedule=(0, 1, 2), selected_layers=["fc3"], selected_samples=[0, 2], rng=rng)
            witnesses = private.proof_witnesses(steps)
            proof = backend.prove(expected, witnesses)
            if not backend.verify(expected, proof):
                raise RuntimeError("honest proof did not verify")
            changed = deepcopy(expected)
            changed["context"] = str(int(changed["context"]) + 1)
            context_rejected = not backend.verify(changed, proof)
            damaged = dict(proof, proof="AAAA")
            corruption_rejected = not backend.verify(expected, damaged)
            changed_witness = deepcopy(witnesses)
            changed_witness[0]["trace"]["after_params"][HEAD_START] += 1
            changed_expected = deepcopy(expected)
            trace = changed_witness[0]["trace"]
            changed_expected["queue"][0]["after_commit"] = backend.commit_batch([dict(domain="checkpoint",
                salt=changed_witness[0]["after_salt"], values=[trace["step_index"] + 1] + trace["after_params"])])[0]
            update_rejected = not backend.check(changed_expected, changed_witness)["valid"]
            if not all((context_rejected, corruption_rejected, update_rejected)):
                raise RuntimeError("a changed statement, proof, or selected update was accepted")
            stem = root / model_type.profile
            write_json(stem.with_suffix(".request.json"), expected)
            write_json(stem.with_suffix(".proof.json"), proof)
            measurements.append(dict(profile=model_type.profile, valid_proof=True, context_rejected=context_rejected,
                corruption_rejected=corruption_rejected, recommitted_update_rejected=update_rejected,
                proof_bytes=proof["proof_bytes"], setup_seconds=proof["setup_seconds"], prove_seconds=proof["prove_seconds"],
                constraints=proof["constraints"]))
            print(json.dumps(measurements[-1]), flush=True)
    write_json(root / "verification.json", dict(real_proofs=True, measurements=measurements))


if __name__ == "__main__":
    main()
