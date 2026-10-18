"""Historical insecure proof-flow simulation; default runner uses recursive_zk_runner."""

import argparse
import csv
import hashlib
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from src.attacks.free_rider import generate_free_rider_update
from src.config.zkvfl_config import ZKVFLConfig, load_zkvfl_config
from src.data.partitions import ClientDataset, iid_partition, label_skew_partition
from src.data.synthetic_images import make_synthetic_image_classification
from src.defenses.anomaly import AnomalyTracker
from src.defenses.layer_selection import layer_importance_from_gradients, select_layers
from src.defenses.sampling import VerificationSampler
from src.fl.aggregation import fedavg
from src.models.numpy_cnn import NumpyCNN, Params
from src.proofs.rempot import ReMPoTProof, generate_rempot_proof, verify_rempot_proof


@dataclass(frozen=True)
class ZKVFLClientUpdate:
    client_id: int
    params: Params
    sample_count: int
    train_loss: float
    layer_importance: dict[str, float]
    training_witness: dict[tuple[str, int], str]
    is_malicious: bool


@dataclass(frozen=True)
class ZKVFLRoundMetric:
    round_index: int
    mode: str
    test_loss: float
    test_accuracy: float
    accepted_clients: str
    rejected_clients: str
    selected_clients: str
    proof_count: int
    proof_generation_time: float
    proof_verification_time: float
    proof_size_bytes: int


class ZKVFLClient:
    def __init__(
        self,
        dataset: ClientDataset,
        config: ZKVFLConfig,
        is_malicious: bool,
    ) -> None:
        self.dataset = dataset
        self.config = config
        self.is_malicious = is_malicious
        self.model = NumpyCNN(
            image_size=config.image_size,
            num_classes=config.num_classes,
            num_filters=config.conv_filters,
            seed=config.seed + dataset.client_id,
        )

    @property
    def client_id(self) -> int:
        return self.dataset.client_id

    @property
    def sample_count(self) -> int:
        return self.dataset.sample_count

    def produce_update(
        self,
        global_params: Params,
        previous_global_params: Params | None,
        round_index: int,
        rng: np.random.Generator,
        attack_enabled: bool,
    ) -> ZKVFLClientUpdate:
        if self.is_malicious and attack_enabled:
            attacked_params = generate_free_rider_update(
                attack_type=self.config.attack_type,
                global_params=global_params,
                previous_global_params=previous_global_params,
                round_index=round_index,
                rng=rng,
                noise_scale=self.config.attack_noise_scale,
            )
            return ZKVFLClientUpdate(
                client_id=self.client_id,
                params=attacked_params,
                sample_count=self.sample_count,
                train_loss=0.0,
                layer_importance={name: 0.0 for name in global_params},
                training_witness={},
                is_malicious=True,
            )

        self.model.set_params(global_params)
        losses: list[float] = []
        gradient_sums = {name: np.zeros_like(value) for name, value in global_params.items()}

        for _ in range(self.config.local_epochs):
            indices = rng.permutation(self.sample_count)
            for start in range(0, self.sample_count, self.config.batch_size):
                batch_indices = indices[start : start + self.config.batch_size]
                x_batch = self.dataset.x[batch_indices]
                y_batch = self.dataset.y[batch_indices]
                loss, gradients = self.model.loss_and_gradients(x_batch, y_batch)
                self.model.apply_gradients(gradients, self.config.learning_rate)
                losses.append(loss)
                for name, gradient in gradients.items():
                    gradient_sums[name] += np.abs(gradient)

        updated_params = self.model.get_params()
        layer_importance = layer_importance_from_gradients(
            gradient_sums, {name: (name,) for name in gradient_sums},
        )
        witness = self._build_training_witness(round_index, updated_params)

        return ZKVFLClientUpdate(
            client_id=self.client_id,
            params=updated_params,
            sample_count=self.sample_count,
            train_loss=float(np.mean(losses)) if losses else 0.0,
            layer_importance=layer_importance,
            training_witness=witness,
            is_malicious=False,
        )

    def _build_training_witness(
        self,
        round_index: int,
        updated_params: Params,
    ) -> dict[tuple[str, int], str]:
        witness = {}
        layer_digests = {
            name: _array_digest(value)
            for name, value in updated_params.items()
        }
        for layer_name, layer_digest in layer_digests.items():
            for sample_id in range(self.sample_count):
                sample_digest = _array_digest(self.dataset.x[sample_id])[:24]
                material = (
                    f"client={self.client_id}|round={round_index}|layer={layer_name}|"
                    f"sample={sample_id}|label={int(self.dataset.y[sample_id])}|"
                    f"sample_digest={sample_digest}|layer_digest={layer_digest}"
                )
                witness[(layer_name, sample_id)] = hashlib.sha256(
                    material.encode("utf-8")
                ).hexdigest()
        return witness


class ZKVFLExperiment:
    def __init__(
        self,
        config: ZKVFLConfig,
        mode: str,
        verbose: bool,
        progress: bool = True,
    ) -> None:
        self.config = config
        self.mode = mode
        self.verbose = verbose
        self.progress = progress
        self.rng = np.random.default_rng(config.seed)
        self.dataset = make_synthetic_image_classification(
            train_samples=config.train_samples,
            test_samples=config.test_samples,
            image_size=config.image_size,
            num_classes=config.num_classes,
            seed=config.seed,
            noise_scale=config.data_noise_scale,
            prototype_strength=config.prototype_strength,
        )
        if config.partition_mode == "iid":
            client_datasets = iid_partition(
                self.dataset.x_train,
                self.dataset.y_train,
                config.num_clients,
                config.seed,
            )
        else:
            client_datasets = label_skew_partition(
                self.dataset.x_train,
                self.dataset.y_train,
                config.num_clients,
                config.seed,
                major_fraction=config.label_skew_major_fraction,
            )
        self.malicious_clients = _choose_malicious_clients(config)
        self.clients = [
            ZKVFLClient(
                dataset=client_dataset,
                config=config,
                is_malicious=client_dataset.client_id in self.malicious_clients,
            )
            for client_dataset in client_datasets
        ]
        self.global_model = NumpyCNN(
            image_size=config.image_size,
            num_classes=config.num_classes,
            num_filters=config.conv_filters,
            seed=config.seed,
        )
        self.previous_global_params: Params | None = None
        self.anomaly_tracker = AnomalyTracker(config.num_clients, config.anomaly_decay)
        self.sampler = VerificationSampler(
            num_clients=config.num_clients,
            selected_clients_per_round=config.selected_clients_per_round,
        )

    def run(self) -> list[ZKVFLRoundMetric]:
        metrics: list[ZKVFLRoundMetric] = []
        initial_loss, initial_accuracy = self.global_model.evaluate(
            self.dataset.x_test,
            self.dataset.y_test,
        )
        if self.progress:
            print(
                f"\n[{self.mode}] initial evaluation: "
                f"test_acc={initial_accuracy:.4f}, test_loss={initial_loss:.4f}",
                flush=True,
            )
        metrics.append(
            ZKVFLRoundMetric(
                round_index=0,
                mode=self.mode,
                test_loss=initial_loss,
                test_accuracy=initial_accuracy,
                accepted_clients="",
                rejected_clients="",
                selected_clients="",
                proof_count=0,
                proof_generation_time=0.0,
                proof_verification_time=0.0,
                proof_size_bytes=0,
            )
        )

        for round_index in range(1, self.config.num_rounds + 1):
            metrics.append(self._run_round(round_index))

        return metrics

    def _run_round(self, round_index: int) -> ZKVFLRoundMetric:
        if self.progress:
            print(
                f"\n[{self.mode}] round {round_index}/{self.config.num_rounds} started",
                flush=True,
            )

        global_params = self.global_model.get_params()
        attack_enabled = self.mode in {"attacked_fedavg", "zkvfl"}
        updates = []
        for client in self.clients:
            role = "free-rider update" if attack_enabled and client.is_malicious else "local training"
            if self.progress:
                print(
                    f"[{self.mode}] round {round_index}: client {client.client_id} -> {role}",
                    flush=True,
                )

            update = client.produce_update(
                global_params=global_params,
                previous_global_params=self.previous_global_params,
                round_index=round_index,
                rng=np.random.default_rng(self.config.seed + round_index * 100 + client.client_id),
                attack_enabled=attack_enabled,
            )
            updates.append(update)

            if self.progress:
                print(
                    f"[{self.mode}] round {round_index}: client {client.client_id} update ready "
                    f"(loss={update.train_loss:.4f}, samples={update.sample_count})",
                    flush=True,
                )

        params_by_client = {update.client_id: update.params for update in updates}
        counts_by_client = {update.client_id: update.sample_count for update in updates}
        anomaly_scores = self.anomaly_tracker.update(global_params, params_by_client, counts_by_client)
        if self.progress and self.mode != "zkvfl":
            top_clients = sorted(
                anomaly_scores.items(),
                key=lambda item: (-item[1], item[0]),
            )[: self.config.selected_clients_per_round]
            top_text = ", ".join(f"{client_id}:{score:.4f}" for client_id, score in top_clients)
            print(
                f"[{self.mode}] round {round_index}: top anomaly scores -> {top_text}",
                flush=True,
            )

        selected_clients: list[int] = []
        proof_results: dict[int, bool] = {}
        proof_generation_time = 0.0
        proof_verification_time = 0.0
        proof_size = 0
        proof_count = 0

        if self.mode == "zkvfl":
            selected_clients, probabilities = self.sampler.select(anomaly_scores)
            if self.verbose:
                print(f"\nRound {round_index} anomaly scores:")
                for client_id in sorted(anomaly_scores):
                    tag = "malicious" if client_id in self.malicious_clients else "honest"
                    print(
                        f"  client {client_id}: score={anomaly_scores[client_id]:.4f}, "
                        f"sample_prob={probabilities[client_id]:.4f}, {tag}"
                    )
                print(f"Round {round_index} selected for anomaly-aware sampling: {selected_clients}")

            updates_by_client = {update.client_id: update for update in updates}
            for client_id in selected_clients:
                update = updates_by_client[client_id]
                selected_layers = select_layers(
                    update.layer_importance,
                    threshold=self.config.layer_threshold,
                    fallback_top_k=1,
                )
                selected_samples = list(range(min(self.config.proof_sample_count, update.sample_count)))
                gen_start = time.perf_counter()
                proof = self._try_generate_proof(
                    update,
                    round_index,
                    selected_layers,
                    selected_samples,
                )
                proof_generation_time += time.perf_counter() - gen_start

                ver_start = time.perf_counter()
                valid = proof is not None and verify_rempot_proof(proof)
                proof_verification_time += time.perf_counter() - ver_start
                proof_results[client_id] = valid
                if proof is not None:
                    proof_count += 1
                    proof_size += proof.proof_size_bytes

                if self.verbose:
                    proof_state = "PASS" if valid else "FAIL"
                    print(
                        f"  proof client {client_id}: {proof_state}, "
                        f"layers={selected_layers}, samples={selected_samples}"
                    )

            self.sampler.update_after_verification(proof_results)

        accepted_updates = []
        rejected_clients = []
        for update in updates:
            if self.mode == "zkvfl" and update.client_id in proof_results and not proof_results[update.client_id]:
                rejected_clients.append(update.client_id)
                continue
            accepted_updates.append(update)

        if not accepted_updates:
            accepted_updates = [min(updates, key=lambda update: anomaly_scores[update.client_id])]

        self.previous_global_params = global_params
        averaged_params = fedavg(
            [update.params for update in accepted_updates],
            [update.sample_count for update in accepted_updates],
        )
        self.global_model.set_params(averaged_params)
        test_loss, test_accuracy = self.global_model.evaluate(self.dataset.x_test, self.dataset.y_test)

        accepted_clients = [update.client_id for update in accepted_updates]
        if self.verbose:
            print(
                f"Round {round_index} result: accepted={accepted_clients}, "
                f"rejected={rejected_clients}, test_acc={test_accuracy:.4f}, "
                f"test_loss={test_loss:.4f}",
                flush=True,
            )
        elif self.progress:
            print(
                f"[{self.mode}] round {round_index} complete: "
                f"accepted={accepted_clients}, rejected={rejected_clients}, "
                f"test_acc={test_accuracy:.4f}, test_loss={test_loss:.4f}",
                flush=True,
            )

        return ZKVFLRoundMetric(
            round_index=round_index,
            mode=self.mode,
            test_loss=test_loss,
            test_accuracy=test_accuracy,
            accepted_clients=" ".join(str(client_id) for client_id in accepted_clients),
            rejected_clients=" ".join(str(client_id) for client_id in rejected_clients),
            selected_clients=" ".join(str(client_id) for client_id in selected_clients),
            proof_count=proof_count,
            proof_generation_time=proof_generation_time,
            proof_verification_time=proof_verification_time,
            proof_size_bytes=proof_size,
        )

    def _try_generate_proof(
        self,
        update: ZKVFLClientUpdate,
        round_index: int,
        selected_layers: list[str],
        selected_samples: list[int],
    ) -> ReMPoTProof | None:
        try:
            return generate_rempot_proof(
                client_id=update.client_id,
                round_index=round_index,
                selected_layers=selected_layers,
                selected_samples=selected_samples,
                training_witness=update.training_witness,
            )
        except ValueError:
            return None


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    config = _config_from_args(args)
    config.validate()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    print("Running full zkVFL prototype")
    print(f"Run mode: {config.run_mode}")
    print(f"Clients: {config.num_clients}")
    print(f"Malicious clients: {config.num_malicious_clients}")
    print(f"Selected for sampling per round: {config.selected_clients_per_round}")
    print(f"Rounds: {config.num_rounds}")
    print(f"Attack: {config.attack_type}")
    print(f"Partition: {config.partition_mode}")

    run_plan = _build_run_plan(config.run_mode)
    completed: dict[str, list[ZKVFLRoundMetric]] = {}

    for mode in run_plan:
        label = "zkvFL/ZKP" if mode == "zkvfl" else mode
        print(f"\nStarting scenario: {label}", flush=True)
        completed[mode] = ZKVFLExperiment(
            config,
            mode=mode,
            verbose=(mode == "zkvfl"),
        ).run()
        _write_metrics(config.output_dir / _metrics_filename(mode), completed[mode])

    print("\nFinal results")
    for mode, metrics in completed.items():
        _print_final(_display_name(mode), metrics)
    print(f"\nMetrics written to: {config.output_dir}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CPU-friendly zkVFL prototype.")
    parser.add_argument("--config", type=Path, default=Path("configs/zkvfl_config.json"))
    parser.add_argument("--run-mode", choices=["all", "zkp", "no_attack", "attacked_fedavg"], default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--malicious-clients", type=int, default=None)
    parser.add_argument("--selected-clients", type=int, default=None)
    parser.add_argument("--attack-type", choices=["simple", "delta", "disguised"], default=None)
    parser.add_argument("--attacker-ratio", type=float, default=None)
    parser.add_argument("--proof-samples", type=int, default=None)
    parser.add_argument("--partition", choices=["iid", "label_skew"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def _config_from_args(args: argparse.Namespace) -> ZKVFLConfig:
    config = load_zkvfl_config(args.config) if args.config.exists() else ZKVFLConfig()
    updates = {}
    if args.run_mode is not None:
        updates["run_mode"] = args.run_mode
    if args.rounds is not None:
        updates["num_rounds"] = args.rounds
    if args.clients is not None:
        updates["num_clients"] = args.clients
    if args.malicious_clients is not None:
        updates["num_malicious_clients"] = args.malicious_clients
    if args.selected_clients is not None:
        updates["selected_clients_per_round"] = args.selected_clients
    if args.attack_type is not None:
        updates["attack_type"] = args.attack_type
    if args.attacker_ratio is not None:
        updates["attacker_ratio"] = args.attacker_ratio
    if args.proof_samples is not None:
        updates["proof_sample_count"] = args.proof_samples
    if args.partition is not None:
        updates["partition_mode"] = args.partition
    if args.seed is not None:
        updates["seed"] = args.seed
    if args.output_dir is not None:
        updates["output_dir"] = args.output_dir
    config = replace(config, **updates)
    if args.attacker_ratio is not None and args.malicious_clients is None:
        malicious_count = max(1, int(round(config.num_clients * args.attacker_ratio)))
        malicious_count = min(malicious_count, config.num_clients - 1)
        config = replace(config, num_malicious_clients=malicious_count)
    return config


def _choose_malicious_clients(config: ZKVFLConfig) -> set[int]:
    malicious_count = config.num_malicious_clients
    return set(range(config.num_clients - malicious_count, config.num_clients))


def _array_digest(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _write_metrics(path: Path, metrics: list[ZKVFLRoundMetric]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ZKVFLRoundMetric.__dataclass_fields__))
        writer.writeheader()
        for metric in metrics:
            writer.writerow(metric.__dict__)


def _print_final(label: str, metrics: list[ZKVFLRoundMetric]) -> None:
    final = metrics[-1]
    print(
        f"{label}: final_accuracy={final.test_accuracy:.4f}, "
        f"final_loss={final.test_loss:.4f}"
    )


def _build_run_plan(run_mode: str) -> list[str]:
    if run_mode == "all":
        return ["no_attack", "attacked_fedavg", "zkvfl"]
    if run_mode == "zkp":
        return ["zkvfl"]
    return [run_mode]


def _metrics_filename(mode: str) -> str:
    if mode == "zkvfl":
        return "zkvfl_metrics.csv"
    return f"{mode}_metrics.csv"


def _display_name(mode: str) -> str:
    if mode == "no_attack":
        return "No-attack FedAvg"
    if mode == "attacked_fedavg":
        return "Attacked FedAvg"
    if mode == "zkvfl":
        return "zkVFL/ZKP"
    return mode
