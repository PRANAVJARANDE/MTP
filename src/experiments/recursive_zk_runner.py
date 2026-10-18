"""Federated CNN training with genuine, sampled Nova training proofs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time

import numpy as np

from src.config.zkvfl_config import ZKVFLConfig, load_zkvfl_config
from src.data.partitions import iid_partition, label_skew_partition
from src.data.synthetic_images import make_synthetic_image_classification
from src.defenses.anomaly import AnomalyTracker
from src.defenses.layer_selection import layer_importance_from_gradients, select_layers
from src.defenses.randomness import SecureGenerator
from src.defenses.sampling import VerificationSampler, select_sample_ids
from src.models.fixedpoint_cnn import FixedPointCNN, StepTrace, quantize_images
from src.proofs.nova import PROFILE, NovaBackend, ProofGenerationError, ProverUnavailable
from src.proofs.training_protocol import (
    ClientPrivateState, RoundSubmission, commit_training, make_challenge,
    register_dataset, training_schedule,
)


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RoundMetric:
    round_index: int
    mode: str
    test_loss: float
    test_accuracy: float
    accepted_clients: str = ""
    rejected_clients: str = ""
    selected_clients: str = ""
    proof_count: int = 0
    proof_generation_time: float = 0.0
    proof_verification_time: float = 0.0
    proof_size_bytes: int = 0
    profile: str = PROFILE


def validate_profile(config: ZKVFLConfig) -> None:
    config.validate()
    required = {
        "image_size": 4, "conv_filters": 1, "num_classes": 2,
        "batch_size": 1, "learning_rate": 1 / 16,
    }
    conflicts = [
        f"{name}={getattr(config, name)!r} (required {value})"
        for name, value in required.items() if getattr(config, name) != value
    ]
    if conflicts:
        raise ValueError(
            f"Unsupported settings for the compiled {PROFILE} proof circuit: "
            + "; ".join(conflicts)
            + ". These five settings are fixed by the circuit. Client counts, "
            "rounds, dataset sizes and proof sample counts can be adjusted independently."
        )
    if config.proof_sample_count > 8:
        raise ValueError(f"{PROFILE} limits proof_sample_count to 8 for bounded circuit size")


def _as_layers(values: tuple[int, ...]) -> dict[str, np.ndarray]:
    # Preserve the same logical conv/fc grouping as the training model.
    return {
        "conv_w": np.asarray(values[:9], dtype=np.float64),
        "conv_b": np.asarray(values[9:10], dtype=np.float64),
        "fc_w": np.asarray(values[10:18], dtype=np.float64),
        "fc_b": np.asarray(values[18:], dtype=np.float64),
    }


def _fake_training(
    initial: list[int], images: np.ndarray, labels: np.ndarray,
    schedule: tuple[int, ...], target: list[int],
) -> list[StepTrace]:
    """A coherent committed trace with fabricated, untrained transitions.

    Attackers still know their data and can construct witnesses. Rejection must
    come from the arithmetic circuit, not a hardcoded empty-witness flag.
    """
    traces = []
    before = tuple(initial)
    for index, sample in enumerate(schedule):
        after = tuple(
            a + ((b - a) * (index + 1) // len(schedule))
            for a, b in zip(initial, target)
        )
        traces.append(StepTrace(
            step_index=index, sample_id=sample, before_params=before,
            input=tuple(int(v) for v in images[sample].reshape(-1)), label=int(labels[sample]),
            conv_pre=(0,) * 4, activations=(0,) * 4, outputs=(0,) * 2,
            errors=(0,) * 2, grad_activations=(0,) * 4, grad_conv=(0,) * 4,
            gradients=(0,) * 20, after_params=after,
        ))
        before = after
    return traces


class RecursiveZKExperiment:
    def __init__(self, config: ZKVFLConfig, mode: str, backend: NovaBackend) -> None:
        validate_profile(config)
        self.config, self.mode, self.backend = config, mode, backend
        # Training remains reproducible; audit challenges must be unpredictable
        # to clients that know the public experiment seed.
        self.rng = SecureGenerator()
        dataset = make_synthetic_image_classification(
            config.train_samples, config.test_samples, 4, 2, config.seed,
            config.data_noise_scale, config.prototype_strength,
        )
        train_x, self.test_x = quantize_images(dataset.x_train), quantize_images(dataset.x_test)
        self.test_y = dataset.y_test
        if config.partition_mode == "iid":
            self.datasets = iid_partition(train_x, dataset.y_train, config.num_clients, config.seed)
        else:
            self.datasets = label_skew_partition(
                train_x, dataset.y_train, config.num_clients, config.seed,
                major_fraction=config.label_skew_major_fraction,
            )
        self.model = FixedPointCNN(seed=config.seed)
        self.private: dict[int, ClientPrivateState] = {}
        if mode == "zkvfl":
            for data in self.datasets:
                self.private[data.client_id] = register_dataset(backend, data.client_id, data.x, data.y)
        # Immutable registrations are server records created before training.
        self.registrations = {client: private.registration for client, private in self.private.items()}
        self.malicious = set(range(config.num_clients - config.num_malicious_clients, config.num_clients))
        self.tracker = AnomalyTracker(config.num_clients, config.anomaly_decay)
        self.sampler = VerificationSampler(
            config.num_clients, config.selected_clients_per_round,
            pass_probability_decay=config.pass_probability_decay, seed=config.seed,
        )
        self.previous_params: list[int] | None = None
        # Changing optimizer arithmetic changes the proven relation. Preserve
        # earlier profiles' metrics and proofs rather than overwriting them.
        self.run_output = config.output_dir / PROFILE
        self.output = self.run_output / mode
        self.output.mkdir(parents=True, exist_ok=True)

    def run(self) -> list[RoundMetric]:
        loss, accuracy = self.model.evaluate(self.test_x, self.test_y)
        metrics = [RoundMetric(0, self.mode, loss, accuracy)]
        for round_index in range(1, self.config.num_rounds + 1):
            metrics.append(self._round(round_index))
            _write_metrics(self.run_output / f"{self.mode}_metrics.csv", metrics)
        return metrics

    def _round(self, round_index: int) -> RoundMetric:
        cfg = self.config
        initial = self.model.get_flat_params()
        submissions: dict[int, RoundSubmission] = {}
        schedules: dict[int, tuple[int, ...]] = {}
        finals: dict[int, tuple[int, ...]] = {}
        print(f"[{self.mode}] round {round_index}/{cfg.num_rounds}: training clients", flush=True)
        for data in self.datasets:
            seed = cfg.seed + round_index * 1000 + data.client_id
            schedule = training_schedule(data.sample_count, cfg.local_epochs, seed)
            schedules[data.client_id] = schedule
            if self.mode != "no_attack" and data.client_id in self.malicious:
                rng = np.random.default_rng(seed)
                noise = np.rint(rng.normal(0, max(1, cfg.attack_noise_scale * 256), 20)).astype(int)
                trend = np.asarray(initial) - np.asarray(self.previous_params or initial)
                if cfg.attack_type == "delta":
                    noise += trend
                elif cfg.attack_type == "disguised":
                    noise = np.rint(noise * (0.6 + 0.4 * np.sin(round_index / 2))).astype(int)
                target = [int(a + n) for a, n in zip(initial, noise)]
                traces = _fake_training(initial, data.x, data.y, schedule, target)
            else:
                local = FixedPointCNN(params=initial)
                traces = local.train(data.x, data.y, epochs=cfg.local_epochs, rng=np.random.default_rng(seed))
            finals[data.client_id] = traces[-1].after_params
            if self.mode == "zkvfl":
                submissions[data.client_id] = commit_training(
                    self.backend, self.private[data.client_id], round_index, traces,
                )

        scores = self.tracker.update(
            _as_layers(tuple(initial)), {client: _as_layers(params) for client, params in finals.items()},
            {data.client_id: data.sample_count for data in self.datasets},
        )
        results: dict[int, bool] = {}
        selected: list[int] = []
        gen_time = ver_time = 0.0
        proof_size = proof_count = 0
        audit_records = []
        if self.mode == "zkvfl":
            selected, probabilities = self.sampler.select(scores, round_index=round_index, rng=self.rng)
            print(f"[{self.mode}] round {round_index}: sampled clients {selected}", flush=True)
            # All submissions and registrations are already frozen at this point.
            for client in selected:
                submission = submissions[client]
                # Cumulative APPLIED quantized SGD gradients: lr_den*(start-end).
                # The server derives this from public models rather than relying
                # on an unproved gradient summary supplied by a client.
                applied_gradients = tuple(16 * (a - b) for a, b in zip(initial, submission.final_params))
                importance = layer_importance_from_gradients(_as_layers(applied_gradients))
                if round_index == 1:
                    count = int(self.rng.integers(1, 3))
                    layers = sorted(str(x) for x in self.rng.choice(["conv", "fc"], count, replace=False))
                else:
                    layers = select_layers(importance, cfg.layer_threshold)
                samples = select_sample_ids(self.registrations[client].sample_count, cfg.proof_sample_count, self.rng)
                stem = f"round-{round_index:03d}-client-{client:03d}"
                request_file = self.output / f"{stem}.request.json"
                proof_file = self.output / f"{stem}.proof.json"
                # A rerun must not leave an older passing proof beside a newly
                # failed submission with the same round/client filename.
                request_file.unlink(missing_ok=True)
                proof_file.unlink(missing_ok=True)
                try:
                    expected, steps = make_challenge(
                        self.backend, self.registrations[client], submission,
                        global_params=initial, round_index=round_index,
                        expected_schedule=schedules[client], selected_layers=layers,
                        selected_samples=samples, rng=self.rng,
                    )
                except ValueError as exc:
                    results[client] = False
                    audit_records.append({
                        "client_id": client, "selected_layers": layers,
                        "sample_ids": samples, "accepted": False,
                        "error": "invalid committed submission: " + str(exc),
                    })
                    print(f"[{self.mode}] client {client}: FAIL (invalid committed submission)", flush=True)
                    continue
                request_file.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
                print(f"[{self.mode}] client {client}: proving layers={layers}, samples={samples}, steps={list(steps)}", flush=True)
                proof = None
                start = time.perf_counter()
                error = None
                try:
                    proof = self.backend.prove(expected, self.private[client].proof_witnesses(steps))
                except ProofGenerationError as exc:
                    error = str(exc)
                gen_time += time.perf_counter() - start
                start = time.perf_counter()
                valid = self.backend.verify(expected, proof)
                ver_time += time.perf_counter() - start
                results[client] = valid
                if proof is not None:
                    proof_count += 1
                    proof_size += proof["proof_bytes"]
                    proof_file.write_text(
                        json.dumps(proof, indent=2) + "\n", encoding="utf-8",
                    )
                audit_records.append({
                    "client_id": client, "selected_layers": layers,
                    "layer_importance": importance, "sample_ids": samples,
                    "step_indices": list(steps), "sampling_probability": probabilities[client],
                    "accepted": valid, "proof_bytes": proof["proof_bytes"] if proof else 0,
                    "constraints": proof["constraints"] if proof else 0, "error": error,
                })
                print(f"[{self.mode}] client {client}: {'PASS' if valid else 'FAIL'}", flush=True)
            self.sampler.update_after_verification(results)
            (self.output / f"round-{round_index:03d}.audit.json").write_text(
                json.dumps(audit_records, indent=2) + "\n", encoding="utf-8",
            )

        accepted = [data for data in self.datasets if results.get(data.client_id, True)]
        self.previous_params = initial
        if accepted:
            count = sum(data.sample_count for data in accepted)
            # Integer FedAvg with defined floor rounding; next round starts here.
            averaged = [sum(finals[data.client_id][i] * data.sample_count for data in accepted) // count for i in range(20)]
            self.model.set_flat_params(averaged)
        # With no accepted updates retain the previous global model. A failed
        # proof is never admitted as an aggregation fallback.
        loss, accuracy = self.model.evaluate(self.test_x, self.test_y)
        accepted_ids = [data.client_id for data in accepted]
        rejected = [client for client, valid in results.items() if not valid]
        print(f"[{self.mode}] round {round_index}: accepted={accepted_ids}, rejected={rejected}, accuracy={accuracy:.4f}", flush=True)
        return RoundMetric(
            round_index, self.mode, loss, accuracy,
            " ".join(map(str, accepted_ids)), " ".join(map(str, rejected)),
            " ".join(map(str, selected)), proof_count, gen_time, ver_time, proof_size,
        )


def _write_metrics(path: Path, metrics: list[RoundMetric]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RoundMetric.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(metric) for metric in metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real recursive Nova ZK proofs for a small fixed-point CNN")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "zkvfl_nova.json")
    parser.add_argument("--prover", type=Path, default=None)
    parser.add_argument("--run-mode", choices=["all", "zkp", "no_attack", "attacked_fedavg"])
    for flag in ["rounds", "clients", "malicious-clients", "selected-clients", "proof-samples", "seed"]:
        parser.add_argument("--" + flag, type=int)
    parser.add_argument("--partition", choices=["iid", "label_skew"])
    parser.add_argument("--attack-type", choices=["simple", "delta", "disguised"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    mapping = {
        "run_mode": "run_mode", "rounds": "num_rounds", "clients": "num_clients",
        "malicious_clients": "num_malicious_clients", "selected_clients": "selected_clients_per_round",
        "proof_samples": "proof_sample_count", "seed": "seed", "partition": "partition_mode",
        "attack_type": "attack_type", "output_dir": "output_dir",
    }
    try:
        config = load_zkvfl_config(args.config)
        config = replace(config, **{
            target: getattr(args, source) for source, target in mapping.items() if getattr(args, source) is not None
        })
        validate_profile(config)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(f"Invalid configuration in {args.config}: {exc}")
    plan = ["no_attack", "attacked_fedavg", "zkvfl"] if config.run_mode == "all" else [
        "zkvfl" if config.run_mode == "zkp" else config.run_mode
    ]
    print(f"Profile: {PROFILE}; Nova + IPA + compressed Spartan ZK proofs", flush=True)
    print("Proof scope: challenged training steps and selected layer updates, authenticated to precommitted data/checkpoints.", flush=True)
    try:
        with NovaBackend(args.prover) as backend:
            for mode in plan:
                RecursiveZKExperiment(config, mode, backend).run()
    except ProverUnavailable as exc:
        parser.exit(2, str(exc) + "\n")
    print(f"Artifacts written to {(config.output_dir / PROFILE).resolve()}", flush=True)


if __name__ == "__main__":
    main()
