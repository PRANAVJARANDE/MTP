"""Two independent, identically initialized threshold-audited FL conditions."""

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from src.data.cifar import dirichlet_partition, load_cifar, stratified_indices
from src.defenses.anomaly import AnomalyTracker
from src.defenses.layer_selection import layer_importance_from_gradients, select_layers
from src.defenses.randomness import SecureGenerator
from src.defenses.sampling import ThresholdVerificationSelector, select_sample_ids
from src.experiments.artifacts import write_json
from src.experiments.vgg11_zk_runner import layers
from src.models.classifier_calibration import CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE, aggregate_prototypes, synthetic_features
from src.models.vgg11_fixedpoint import CifarCompactVGG11, PROFILE
from src.proofs.cifar_nova import CifarNovaBackend
from src.proofs.committed_training import evaluate_native, register_native, train_native
from src.proofs.vgg11_protocol import make_challenge, training_schedule


CONDITIONS = ("baseline", "calibrated")


def progress(message):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


DEFAULTS = dict(
    seed=7, num_clients=8, num_rounds=100, train_samples=50000,
    validation_samples=5000, test_samples=10000, dirichlet_alpha=0.1,
    local_epochs=1, proof_threshold=1.0, threshold_direction="above",
    threshold_use_verification_history=False, pass_probability_decay=0.6,
    anomaly_decay=0.7, proof_sample_count=2, layer_threshold=0.15,
    synthetic_samples_per_class=32, calibration_epochs=1,
    evaluation_interval=5, report_interval=5, cpu_threads=4,
    data_dir="data", output_dir="outputs/non_iid_comparison/seed7_8clients_100rounds_threshold1",
    initial_model_path=None,
    calibration_proof_profile=CALIBRATION_PROFILE,
    export_excel=True, proofs_enabled=True,
)


def read_config(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if set(raw) - set(DEFAULTS):
        raise ValueError("unknown configuration keys: " + str(set(raw) - set(DEFAULTS)))
    cfg = dict(DEFAULTS, **raw)
    integers = ("seed", "num_clients", "num_rounds", "train_samples", "validation_samples", "test_samples",
                "local_epochs", "proof_sample_count", "synthetic_samples_per_class", "calibration_epochs",
                "evaluation_interval", "report_interval", "cpu_threads")
    for key in integers:
        if type(cfg[key]) is not int or cfg[key] < (0 if key == "seed" else 1):
            raise ValueError("invalid " + key)
    if cfg["train_samples"] < cfg["validation_samples"] + cfg["num_clients"] or cfg["train_samples"] > 50000 or cfg["test_samples"] > 10000:
        raise ValueError("invalid CIFAR data split")
    if cfg["proof_sample_count"] > 8:
        raise ValueError("at most eight distinct samples can be folded per audit")
    for key in ("dirichlet_alpha", "anomaly_decay", "pass_probability_decay", "layer_threshold", "proof_threshold"):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or not math.isfinite(cfg[key]):
            raise ValueError("invalid " + key)
    if cfg["dirichlet_alpha"] <= 0 or not 0 <= cfg["anomaly_decay"] < 1 or not 0 <= cfg["layer_threshold"] <= 1:
        raise ValueError("invalid partition, score, or layer settings")
    for key in ("export_excel", "threshold_use_verification_history", "proofs_enabled"):
        if type(cfg[key]) is not bool:
            raise ValueError("invalid " + key)
    if cfg["initial_model_path"] is not None and (not isinstance(cfg["initial_model_path"], str) or not cfg["initial_model_path"]):
        raise ValueError("initial_model_path must be a nonempty path or null")
    if cfg["calibration_proof_profile"] not in (CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE):
        raise ValueError("unsupported calibration proof profile")
    ThresholdVerificationSelector(cfg["num_clients"], cfg["proof_threshold"], cfg["threshold_direction"], cfg["pass_probability_decay"], cfg["threshold_use_verification_history"])
    return cfg


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)
    os.replace(temporary, path)


def classification(evaluation):
    confusion = np.asarray(evaluation["confusion"], dtype=np.int64)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    tp = confusion.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(10), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(10), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(10), where=precision + recall != 0)
    return dict(loss=evaluation["loss"], accuracy=float(tp.sum() / confusion.sum()),
                balanced_accuracy=float(recall.mean()), macro_f1=float(f1.mean()),
                sample_count=int(confusion.sum()), confusion_matrix=confusion.tolist(),
                per_class=[dict(class_id=i, support=int(support[i]), precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i])) for i in range(10)])


class PairedExperiment:
    def make_backend(self, *, calibration=False):
        return CifarNovaBackend(profile=self.cfg['calibration_proof_profile']) if calibration else CifarNovaBackend()

    def make_anomaly_tracker(self, state):
        return AnomalyTracker(self.cfg['num_clients'], self.cfg['anomaly_decay'],
                              {int(k): v for k, v in state['anomaly_scores'].items()})

    def load_dataset(self, cfg):
        return load_cifar("cifar10", cfg["data_dir"], download=False, train_samples=cfg["train_samples"], test_samples=cfg["test_samples"], seed=cfg["seed"])

    def partition(self, labels, cfg):
        return dirichlet_partition(labels, cfg["num_clients"], cfg["dirichlet_alpha"], cfg["seed"])

    def __init__(self, cfg, *, resume=False, until_round=None):
        self.cfg = cfg
        self.root = Path(cfg["output_dir"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.until = min(until_round or cfg["num_rounds"], cfg["num_rounds"])
        self.resume = resume
        self.started = time.perf_counter()
        self.secure = SecureGenerator()
        dataset = self.load_dataset(cfg)
        hold = stratified_indices(dataset.y_train, cfg["validation_samples"], cfg["seed"] + 97)
        train = np.setdiff1d(np.arange(len(dataset.y_train)), hold)
        self.x = CifarCompactVGG11.preprocess(dataset.x_train[train]).astype(np.int32)
        self.y = dataset.y_train[train]
        self.vx = CifarCompactVGG11.preprocess(dataset.x_train[hold]).astype(np.int32)
        self.vy = dataset.y_train[hold]
        self.tx = CifarCompactVGG11.preprocess(dataset.x_test).astype(np.int32)
        self.ty = dataset.y_test
        self.parts = self.partition(self.y, cfg)
        if cfg["initial_model_path"] is None:
            self.initial = CifarCompactVGG11(cfg["seed"]).get_flat_params()
        else:
            saved_initial = json.loads(Path(cfg["initial_model_path"]).read_text(encoding="utf-8-sig"))
            if not isinstance(saved_initial, dict) or saved_initial.get("profile") != PROFILE:
                raise ValueError("saved initial model has the wrong numerical profile")
            self.initial = CifarCompactVGG11(params=saved_initial.get("params", [])).get_flat_params()
            if digest(self.initial) != saved_initial.get("sha256"):
                raise ValueError("saved initial model checksum does not match its weights")
        self.initial_hash = digest(self.initial)
        client_rows = []
        for client, ids in enumerate(self.parts):
            counts = np.bincount(self.y[ids], minlength=10)
            fractions = counts[counts > 0] / len(ids)
            entropy = float(-np.sum(fractions * np.log(fractions)) / np.log(10))
            client_rows.append(dict(client_id=client, sample_count=len(ids), label_entropy=entropy,
                                    dominant_class_share=float(counts.max() / len(ids)),
                                    class_counts=counts.tolist(), indices_sha256=digest(dataset.train_indices[train[ids]])))
        content_hash = hashlib.sha256(dataset.x_train.tobytes() + dataset.y_train.tobytes() + dataset.x_test.tobytes() + dataset.y_test.tobytes()).hexdigest()
        self.fingerprint = hashlib.sha256((self.initial_hash + content_hash + digest(dataset.train_indices[train]) + digest(dataset.train_indices[hold])
                                          + digest(dataset.test_indices) + json.dumps(client_rows, sort_keys=True)).encode()).hexdigest()
        manifest = dict(config=cfg, profile=PROFILE, calibration_profile=cfg["calibration_proof_profile"],
                        initial_model_sha256=self.initial_hash, pairing_sha256=self.fingerprint, dataset_sha256=content_hash,
                        dataset_source=dataset.source_url, archive_md5=dataset.archive_md5,
                        clients=client_rows, class_names=list(dataset.class_names),
                        conditions=list(CONDITIONS), num_malicious_clients=0,
                        execution="Independent model states advanced in paired rounds. Read-only registered datasets and native proving keys are reused.",
                        training_images=len(train), validation_images=len(hold), test_images=len(self.ty),
                        adaptations=["Compact 1166-parameter fixed-point VGG11 and squared one-hot loss in both conditions",
                                     "Inclusive threshold replaces the published probabilistic client-selection policy in both conditions",
                                     "Threshold score is EMA anomaly times successful-proof multiplier when history is enabled",
                                     "Calibration-only adaptation of RoFLCCA with balanced synthetic fc3 updates after local image SGD",
                                     "Prior-round local-encoder class prototypes are equally averaged across clients containing each class",
                                     "Gaussian sampling uses standard deviation sqrt(between-client prototype variance)",
                                     "Adversarial training and alignment are outside this experiment"],
                        proof_scope="Actual Nova/Spartan ZK proofs cover sampled real-image steps/layers and separate sampled calibration steps. Gaussian/statistic provenance and aggregation are outside the circuits.",
                        sources=[dict(title="zkVFL", url="https://doi.org/10.1109/JIOT.2025.3638886"),
                                 dict(title="RoFLCCA", url="https://doi.org/10.1109/JIOT.2025.3634793", local_pdf=r"D:\Work\MTP\MTP Docs\non-iid.pdf", section="III-B, equations 4-8")])
        old_manifest = self.root / "manifest.json"
        if old_manifest.exists():
            old = json.loads(old_manifest.read_text())
            if dict(DEFAULTS, **old["config"]) != cfg or old["pairing_sha256"] != self.fingerprint:
                raise ValueError("existing output has a different configuration or data partition")
            if not resume:
                raise ValueError("existing experiment requires --resume or a fresh output directory")
        write_json(old_manifest, manifest)
        write_json(self.root / "initial_model.json", dict(profile=PROFILE, sha256=self.initial_hash, params=self.initial))
        np.savez(self.root / "split_indices.npz", train=dataset.train_indices[train], validation=dataset.train_indices[hold],
                 test=dataset.test_indices, **{f"client_{i}": ids for i, ids in enumerate(self.parts)})

    def status(self, condition, phase, **extra):
        write_json(self.root / "status.json", dict(state="running", condition=condition, phase=phase,
                   pid=os.getpid(), configured_rounds=self.cfg["num_rounds"], updated_utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=time.perf_counter() - self.started, **extra))

    def load_state(self, condition):
        path = self.root / condition / "checkpoint.json"
        if path.exists():
            state = json.loads(path.read_text())
            if state["pairing_sha256"] != self.fingerprint or state["initial_model_sha256"] != self.initial_hash:
                raise ValueError("checkpoint pairing or initialization mismatch")
            completed = state["completed_rounds"]
            if type(completed) is not int or not 0 <= completed <= self.cfg["num_rounds"] or completed != len(state["rounds"]) - 1:
                raise ValueError("invalid checkpoint round history")
            if state["condition"] != condition or any(row["round"] != index or row["condition"] != condition for index, row in enumerate(state["rounds"])):
                raise ValueError("checkpoint has a different condition or incomplete round sequence")
            if len(state["clients"]) != self.cfg["num_clients"] * completed or sum(row["proof_count"] for row in state["rounds"]) != len(state["proofs"]):
                raise ValueError("checkpoint client/proof records do not reconcile")
            CifarCompactVGG11(params=state["global_params"])
            for key in ("anomaly_scores", "multipliers"):
                values = state[key]
                if set(values) != {str(i) for i in range(self.cfg["num_clients"])} or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values.values()):
                    raise ValueError("invalid checkpoint " + key)
            return state
        return dict(condition=condition, initial_model_sha256=self.initial_hash, pairing_sha256=self.fingerprint,
                    completed_rounds=0, global_params=self.initial, statistics={}, rounds=[], clients=[], proofs=[],
                    anomaly_scores={str(i): 1e-6 for i in range(self.cfg["num_clients"])}, multipliers={str(i): 1.0 for i in range(self.cfg["num_clients"])})

    def save(self, state):
        directory = self.root / state["condition"]
        write_json(directory / "checkpoint.json", state)
        for name in ("rounds", "clients", "proofs"):
            write_csv(directory / f"{name}.csv", state[name])

    def audit_stage(self, backend, private, submission, initial, schedule, checked, stem, condition, round_index, stage):
        samples = select_sample_ids(private.registration.sample_count, self.cfg["proof_sample_count"], self.secure)
        expected, indices = make_challenge(backend, private.registration, submission, global_params=initial,
            round_index=round_index, expected_schedule=schedule, selected_layers=checked, selected_samples=samples, rng=self.secure)
        write_json(stem.with_suffix(".request.json"), expected)
        witnesses = private.proof_witnesses(indices)
        self.status(condition, "proving", round=round_index, client_id=private.registration.client_id, stage=stage)
        progress(f"[{condition}] round {round_index}: client {private.registration.client_id} {stage} proof START")
        t = time.perf_counter()
        proof = backend.prove(expected, witnesses)
        generation = time.perf_counter() - t
        write_json(stem.with_suffix(".proof.json"), proof)
        t = time.perf_counter()
        valid = backend.verify(expected, proof)
        verification = time.perf_counter() - t
        if not valid:
            raise RuntimeError("an honestly generated proof failed verification")
        progress(f"[{condition}] round {round_index}: client {private.registration.client_id} {stage} proof PASS; generation={generation:.1f}s verification={verification:.1f}s")
        return dict(condition=condition, round=round_index, client_id=private.registration.client_id, stage=stage,
                    profile=proof["profile"], passed=True, proof_bytes=proof["proof_bytes"], constraints=proof["constraints"],
                    generation_seconds=generation, setup_seconds=proof["setup_seconds"], proving_seconds=proof["prove_seconds"],
                    verification_seconds=verification, audited_steps=len(indices), sample_ids=samples,
                    step_indices=list(indices), layers=checked)

    def run_condition(self, condition):
        cfg = self.cfg
        state = self.load_state(condition)
        if state["completed_rounds"] >= self.until:
            return
        directory = self.root / condition
        directory.mkdir(parents=True, exist_ok=True)
        tracker = self.make_anomaly_tracker(state)
        selector = ThresholdVerificationSelector(cfg["num_clients"], cfg["proof_threshold"], cfg["threshold_direction"],
                       cfg["pass_probability_decay"], cfg["threshold_use_verification_history"],
                       {int(k): v for k, v in state["multipliers"].items()})
        backend = self.backend
        head_backend = self.head_backend if condition == "calibrated" else None
        private = self.private
        if not state["rounds"]:
            progress(f"[{condition}] evaluating the initial model (round 0)")
            metrics = classification(evaluate_native(backend, 100, state["global_params"]))
            test = classification(evaluate_native(backend, 101, state["global_params"]))
            state["rounds"].append(dict(condition=condition, round=0, validation_accuracy=metrics["accuracy"],
                validation_loss=metrics["loss"], test_accuracy=test["accuracy"], test_loss=test["loss"],
                audit_count=0, proof_count=0, proof_bytes=0, generation_seconds=0, setup_seconds=0,
                proving_seconds=0, verification_seconds=0, training_seconds=0, calibration_seconds=0,
                commitment_seconds=0, feature_seconds=0, communication_bytes=0, wall_seconds=0,
                mean_distance=0, mean_raw_score=0, mean_priority=0))
            self.save(state)
        for round_index in range(state["completed_rounds"] + 1, self.until + 1):
            progress(f"[{condition}] round {round_index}/{cfg['num_rounds']} START; all {cfg['num_clients']} clients honest")
            started = time.perf_counter()
            initial = list(state["global_params"])
            statistics = {int(k): v for k, v in state["statistics"].items()}
            submissions, head_submissions, schedules, head_schedules = {}, {}, {}, {}
            finals, intermediates, importance, prototypes, head_private = {}, {}, {}, {}, {}
            training_seconds = commitment_seconds = feature_seconds = calibration_seconds = 0.0
            communication_bytes = 0
            numerical_diagnostics = {}
            for client, ids in enumerate(self.parts):
                progress(f"[{condition}] round {round_index}: training client {client}, images={len(ids)}")
                self.status(condition, "client_training", round=round_index, client_id=client,
                            completed_rounds=state["completed_rounds"])
                schedule = training_schedule(len(ids), cfg["local_epochs"], cfg["seed"] + 1000 * round_index + client)
                schedules[client] = schedule
                submission, response = train_native(backend, private[client], initial, schedule, round_index, prototypes=condition == "calibrated")
                submissions[client] = submission
                numerical_diagnostics[client] = {'image': response.get('range_stats', {})}
                intermediates[client] = list(submission.final_params)
                finals[client] = list(submission.final_params)
                importance[client] = layer_importance_from_gradients(layers(response["gradient_sum"]))
                training_seconds += response["training_seconds"]
                commitment_seconds += response["commitment_seconds"]
                feature_seconds += response["feature_seconds"]
                if condition == "calibrated":
                    prototypes[client] = {int(k): v for k, v in response["prototypes"].items()}
                    communication_bytes += len(json.dumps(response["prototypes"]).encode())
                if statistics and head_backend is not None:
                    t = time.perf_counter()
                    sx, sy = synthetic_features(statistics, cfg["synthetic_samples_per_class"], cfg["seed"] + 100000 * round_index + client)
                    head_private[client] = register_native(head_backend, client, sx, sy)
                    hs = training_schedule(len(sy), cfg["calibration_epochs"], cfg["seed"] + 200000 * round_index + client)
                    head_schedules[client] = hs
                    head_submission, head_response = train_native(head_backend, head_private[client], finals[client], hs, round_index)
                    head_submissions[client] = head_submission
                    numerical_diagnostics[client]['calibration'] = head_response.get('range_stats', {})
                    finals[client] = list(head_submission.final_params)
                    calibration_seconds += time.perf_counter() - t
            counts = {client: len(ids) for client, ids in enumerate(self.parts)}
            scores = tracker.update(layers(initial), {i: layers(p) for i, p in finals.items()}, counts)
            multipliers = dict(selector.probability_multipliers)
            selected, priorities = selector.select(scores)
            progress(f"[{condition}] round {round_index}: proof threshold={cfg['proof_threshold']}; selected={selected}; scores="
                     + ", ".join(f"C{i}={priorities[i]:.4f}" for i in range(self.cfg["num_clients"])))
            round_proofs = []
            for client in (selected if cfg["proofs_enabled"] else []):
                stem = directory / f"round-{round_index:03d}-client-{client:03d}-image"
                round_proofs.append(self.audit_stage(backend, private[client], submissions[client], initial,
                    schedules[client], select_layers(importance[client], cfg["layer_threshold"]), stem,
                    condition, round_index, "image"))
                if client in head_submissions:
                    stem = directory / f"round-{round_index:03d}-client-{client:03d}-calibration"
                    round_proofs.append(self.audit_stage(head_backend, head_private[client], head_submissions[client], intermediates[client],
                        head_schedules[client], ["fc3"], stem, condition, round_index, "calibration"))
                selector.update_after_verification({client: True})
            values = np.asarray([finals[i] for i in range(self.cfg["num_clients"])], dtype=np.int64)
            weights = np.asarray([counts[i] for i in range(self.cfg["num_clients"])], dtype=np.int64)
            aggregate = (values * weights[:, None]).sum(axis=0) // weights.sum()
            aggregate_delta = np.average(values - np.asarray(initial), weights=weights, axis=0)
            rows = []
            for client in range(self.cfg["num_clients"]):
                delta = values[client] - np.asarray(initial)
                distance = float(np.linalg.norm(delta - aggregate_delta) / 65536)
                denom = np.linalg.norm(delta) * np.linalg.norm(aggregate_delta)
                cosine = float(np.dot(delta, aggregate_delta) / denom) if denom > 1e-12 else 1.0
                previous = [r for r in state["clients"] if r["client_id"] == client]
                prior_streak = previous[-1]["audit_streak"] if previous else 0
                own_proofs = [p for p in round_proofs if p["client_id"] == client]
                rows.append(dict(condition=condition, round=round_index, client_id=client, sample_count=counts[client],
                    numeric_diagnostics=numerical_diagnostics[client],
                    raw_anomaly_score=scores[client], verification_multiplier=multipliers[client],
                    threshold_score=priorities[client], proof_requested=client in selected,
                    raw_threshold_exceeded=scores[client] >= cfg["proof_threshold"] if cfg["threshold_direction"] == "above" else scores[client] <= cfg["proof_threshold"],
                    distance=distance, cosine=cosine, update_norm=float(np.linalg.norm(delta) / 65536),
                    audit_streak=prior_streak + 1 if own_proofs else 0,
                    proof_count=len(own_proofs), proving_seconds=sum(p["proving_seconds"] for p in own_proofs),
                    calibration_applied=client in head_submissions, calibration_steps=len(head_schedules.get(client, ())),
                    actually_malicious=False))
            if condition == "calibrated":
                statistics = aggregate_prototypes(prototypes)
                communication_bytes += len(json.dumps(statistics).encode()) * cfg["num_clients"]
            evaluate = round_index % cfg["evaluation_interval"] == 0 or round_index == self.until
            if evaluate:
                progress(f"[{condition}] round {round_index}: evaluating validation accuracy on {len(self.vy)} images")
            validation = classification(evaluate_native(backend, 100, aggregate)) if evaluate else None
            test = classification(evaluate_native(backend, 101, aggregate)) if round_index == cfg["num_rounds"] else None
            record = dict(condition=condition, round=round_index,
                validation_accuracy=validation["accuracy"] if validation else None,
                validation_loss=validation["loss"] if validation else None,
                test_accuracy=test["accuracy"] if test else None, test_loss=test["loss"] if test else None,
                proof_execution="executed" if cfg["proofs_enabled"] else "not_executed",
                audit_count=len(selected) if cfg["proofs_enabled"] else 0, proof_count=len(round_proofs), proof_bytes=sum(p["proof_bytes"] for p in round_proofs),
                training_seconds=training_seconds, calibration_seconds=calibration_seconds, commitment_seconds=commitment_seconds,
                feature_seconds=feature_seconds, communication_bytes=communication_bytes,
                mean_distance=float(np.mean([r["distance"] for r in rows])),
                mean_raw_score=float(np.mean(list(scores.values()))), mean_priority=float(np.mean(list(priorities.values()))),
                selected_clients=selected, wall_seconds=time.perf_counter() - started,
                **{key: sum(p[key] for p in round_proofs) for key in ("generation_seconds", "setup_seconds", "proving_seconds", "verification_seconds")})
            state["rounds"].append(record)
            state["clients"].extend(rows)
            state["proofs"].extend(round_proofs)
            state.update(completed_rounds=round_index, global_params=aggregate.tolist(), statistics=statistics,
                         anomaly_scores=tracker.scores, multipliers=selector.probability_multipliers)
            self.save(state)
            if validation:
                write_json(directory / "validation_latest.json", dict(round=round_index, **validation))
            if test:
                write_json(directory / "test_final.json", dict(round=round_index, **test))
            accuracy = f"{validation['accuracy']:.2%}" if validation else "not evaluated"
            loss = f"{validation['loss']:.6f}" if validation else "not evaluated"
            progress(f"[{condition}] round {round_index}/{cfg['num_rounds']} SAVED: clients audited={record['audit_count']}, proofs={len(round_proofs)}, validation_accuracy={accuracy}, validation_loss={loss}, wall={record['wall_seconds']:.1f}s")
            if cfg["export_excel"] and (round_index % cfg["report_interval"] == 0 or round_index == self.until):
                self.export_report()
            self.status(condition, "round_completed", round=round_index, completed_rounds=round_index)
            yield state

    def export_report(self, *, required=False):
        from src.experiments.non_iid_reporting import export_comparison
        try:
            result = export_comparison(self.root)
            (self.root / "report_error.json").unlink(missing_ok=True)
            return result
        except Exception as exc:
            write_json(self.root / "report_error.json", dict(error=str(exc), updated_utc=datetime.now(timezone.utc).isoformat()))
            if required:
                raise
            print("Excel refresh failed. Checkpoints are preserved and training continues: " + str(exc), flush=True)

    def run(self):
        states = [self.load_state(condition) for condition in CONDITIONS]
        progress(f"Paired comparison: {self.cfg['num_clients']} honest clients; train={len(self.y)}, validation={len(self.vy)}, test={len(self.ty)}; seed={self.cfg['seed']}, alpha={self.cfg['dirichlet_alpha']}")
        progress(f"Initial model SHA256={self.initial_hash}; validation every {self.cfg['evaluation_interval']} round(s); output={self.root}")
        progress("Saved rounds: " + ", ".join(f"{s['condition']}={s['completed_rounds']}" for s in states))
        if any(state["completed_rounds"] < self.until for state in states):
            with ExitStack() as stack:
                self.backend = stack.enter_context(self.make_backend())
                self.head_backend = stack.enter_context(self.make_backend(calibration=True))
                self.status("both", "registering_datasets")
                self.private = {}
                for client, ids in enumerate(self.parts):
                    self.status("both", "registering_datasets", client_id=client)
                    self.private[client] = register_native(self.backend, client, self.x[ids], self.y[ids])
                register_native(self.backend, 100, self.vx, self.vy, evaluation=True)
                register_native(self.backend, 101, self.tx, self.ty, evaluation=True)
                runners = [self.run_condition(condition) for condition in CONDITIONS]
                try:
                    for _ in range(self.until):
                        for runner in runners:
                            next(runner, None)
                finally:
                    for runner in runners:
                        runner.close()
        states = [self.load_state(condition) for condition in CONDITIONS]
        complete = all(state["completed_rounds"] == self.cfg["num_rounds"] for state in states)
        summary = dict(state="completed" if complete else "checkpointed", completed_rounds={s["condition"]: s["completed_rounds"] for s in states},
                       initial_model_sha256=self.initial_hash, pairing_sha256=self.fingerprint,
                       elapsed_seconds=time.perf_counter() - self.started)
        write_json(self.root / "status.json", summary)
        if complete:
            write_json(self.root / "completed.json", summary)
        if self.cfg["export_excel"]:
            self.export_report(required=True)
        progress(f"Comparison {summary['state']}: {summary['completed_rounds']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/non_iid_comparison.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until-round", type=int, help="checkpoint both independent runs at this round")
    args = parser.parse_args(argv)
    cfg = read_config(args.config)
    if args.until_round is not None and args.until_round < 1:
        parser.error("--until-round must be positive")
    root = Path(cfg["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "run.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError("an experiment lock exists; inspect its process before resuming")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    os.environ["RAYON_NUM_THREADS"] = str(cfg["cpu_threads"])
    power = None
    try:
        if os.name == "nt":
            import ctypes
            power = ctypes.windll.kernel32
            power.SetThreadExecutionState(0x80000001)
        experiment = PairedExperiment(cfg, resume=args.resume, until_round=args.until_round)
        experiment.run()
        (root / "failed.json").unlink(missing_ok=True)
        return 0
    except KeyboardInterrupt:
        saved = {}
        for condition in CONDITIONS:
            checkpoint = root / condition / "checkpoint.json"
            saved[condition] = json.loads(checkpoint.read_text())["completed_rounds"] if checkpoint.exists() else 0
        write_json(root / "status.json", dict(state="interrupted", completed_rounds=saved,
                   pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat()))
        progress(f"Interrupted. Saved rounds: {saved}. Resume replays only the unfinished round.")
        return 130
    except Exception as exc:
        failure = dict(state="failed", error=str(exc), pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat())
        write_json(root / "failed.json", failure)
        write_json(root / "status.json", failure)
        raise
    finally:
        if power is not None:
            power.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)
