"""Collect measured experiment data and invoke the bundled Excel authoring tool."""

from __future__ import annotations
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import numpy as np
from src.models.vgg11_fixedpoint import LEARNING_RATE_DENOMINATOR, PROFILE, SCALE


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path(os.environ.get("CODEX_PRIMARY_RUNTIME", Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"))


def classification_stats(model, images, labels, class_names):
    predictions = model.predict(images)
    labels = np.asarray(labels, dtype=np.int64)
    confusion = np.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)
    support, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    tp = confusion.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(10, dtype=float), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(10, dtype=float), where=support != 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(10, dtype=float), where=(precision+recall) != 0)
    loss, accuracy = model.evaluate(images, labels)
    return dict(sample_count=len(labels), loss=loss, accuracy=accuracy,
                balanced_accuracy=float(recall.mean()), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), macro_f1=float(f1.mean()),
                weighted_f1=float(np.average(f1, weights=support)), confusion_matrix=confusion.tolist(),
                per_class=[dict(class_id=i, class_name=str(class_names[i]), support=int(support[i]),
                                predicted_count=int(predicted[i]), precision=float(precision[i]),
                                recall=float(recall[i]), f1=float(f1[i])) for i in range(10)],
                zero_division_policy="precision/recall/F1 use 0 when denominator is zero",
                proof_scope="evaluation metrics are measured normally; they are not accuracy SNARK claims")


def resource_snapshot(native_pid=None):
    try:
        import psutil
    except ImportError:
        return {}
    result = {}
    for prefix, pid in (("python", os.getpid()), ("native", native_pid)):
        if pid is None:
            continue
        try:
            process = psutil.Process(pid)
            memory, cpu = process.memory_info(), process.cpu_times()
            result[prefix + "_rss_bytes"] = memory.rss
            result[prefix + "_peak_rss_bytes_to_date"] = getattr(memory, "peak_wset", memory.rss)
            result[prefix + "_cpu_seconds"] = cpu.user + cpu.system
        except (psutil.Error, OSError):
            continue
    return result


def collect_report_data(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get('learning_only'):
        raise ValueError('A training-only pilot cannot be exported as a ZK experiment report')
    if manifest.get("profile") != PROFILE:
        raise ValueError("The report requires a VGG11 experiment manifest")
    rounds, audits, classes, confusion, clients, evaluations = [], [], [], [], [], []
    complete = (output / "completed.json").is_file()
    for group in sorted(output.glob("seed-*/*")):
        checkpoint = group / "checkpoint.json"
        if not checkpoint.is_file():
            continue
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        rounds.extend(saved["metrics"])
        for audit_file in sorted(group.glob("round-*.audit.json")):
            round_number = int(audit_file.name.split(".")[0].split("-")[1])
            for row in json.loads(audit_file.read_text(encoding="utf-8")):
                item = dict(row, round=round_number, mode=saved["mode"], seed=saved["seed"])
                proof_file = group / f"round-{round_number:03d}-client-{row['client_id']:03d}.proof.json"
                if proof_file.is_file():
                    proof = json.loads(proof_file.read_text(encoding="utf-8"))
                    item.update(native_prove_seconds=proof.get("prove_seconds"), proof_steps=proof["steps"],
                                proof_profile=proof["profile"], proof_artifact_bytes=proof_file.stat().st_size)
                else:
                    item.update(native_prove_seconds=None, proof_steps=len(row["step_indices"]),
                                proof_profile=manifest["profile"], proof_artifact_bytes=0)
                audits.append(item)
        details = group / "classification.json"
        if details.is_file():
            for split, info in json.loads(details.read_text(encoding="utf-8")).items():
                if split not in {"train", "validation", "test"}:
                    continue
                evaluations.append(dict(seed=saved["seed"], mode=saved["mode"], split=split,
                                        **{k: v for k, v in info.items() if k not in {"per_class", "confusion_matrix"}}))
                for row in info["per_class"]:
                    classes.append(dict(row, seed=saved["seed"], mode=saved["mode"], split=split))
                for actual, values in enumerate(info["confusion_matrix"]):
                    for predicted, count in enumerate(values):
                        confusion.append(dict(seed=saved["seed"], mode=saved["mode"], split=split,
                                              actual_class=actual, predicted_class=predicted, count=count))
        distribution = group / "client_data.json"
        if distribution.is_file():
            clients.extend(dict(row, seed=saved["seed"], mode=saved["mode"]) for row in json.loads(distribution.read_text()))
    proof_validations, validation_measurements = [], {}
    validation_path = ROOT / "outputs/vgg11_zk/validation/verification.json"
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        proof_validations = [
            dict(test=item["name"], status="PASS" if item.get("valid") or item.get("rejected") else "FAIL")
            for item in validation["checks"]
        ]
        validation_measurements = {k: v for k, v in validation.items() if k != "checks"}
    run_timing_path = output / "run_timing.json"
    run_timing = json.loads(run_timing_path.read_text()) if run_timing_path.is_file() else {}
    gate_path=output/'learning_preflight.json'
    gate=json.loads(gate_path.read_text()) if gate_path.is_file() else None
    gate_summary={} if gate is None else {k:gate.get(k) for k in ('passed','train_images','validation_images','initial_accuracy','wall_seconds')}
    if gate is not None:
        gate_summary['final_accuracy']=gate['rounds'][-1]['validation_accuracy']
        gate_summary['scope']='Training-only holdout sanity check; official test split unused'
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), completed=complete,
                manifest=manifest, rounds=rounds, audits=audits, classes=classes,
                confusion=confusion, clients=clients, evaluations=evaluations,
                validation=proof_validations, validation_measurements=validation_measurements, run_timing=run_timing,
                learning_preflight=gate_summary,
                numerical_profile=dict(scale=SCALE, learning_rate_denominator=LEARNING_RATE_DENOMINATOR,
                                       negative_slope_denominator=8),
                environment=dict(platform=platform.platform(), logical_cpus=os.cpu_count(),
                                 processor=platform.processor(), numpy=np.__version__, python=platform.python_version()),
                scope=["Reduced-width VGG11: 1,166 parameters, eight convolutions, three dense layers, RGB32",
                       "LeakyReLU 1/8, max pooling, squared one-hot loss, clipped fixed-point SGD are documented adaptations",
                       "Direct convolution constraints; zkCNN Algorithm 1-inspired constrained sumcheck in dense dots",
                       "Nova folds sampled SGD steps per client, then Spartan/IPA compresses to a zero-knowledge proof",
                       "Client selection uses anomaly-weighted random draws; layer selection uses accumulated clipped gradient norms",
                       "Sampled client steps and selected layer updates only; no certificate of every epoch or every client",
                       "Global aggregation, validation selection, preprocessing and evaluation are outside the circuit",
                       "Validation-only backtracking can keep a previous global model; test accuracy can fluctuate",
                       "One ZK federated mode, no comparison or attack experiment",
                       "No full-width VGG11, FFT/GKR or Hyrax reproduction"],
                sources=[dict(name="zkCNN paper", source="https://eprint.iacr.org/2021/673", sections="Algorithm 1; Sections 3 and 4"),
                         dict(name="Author repository", source="https://github.com/TAMUCrypto/zkCNN", sections="README: incomplete zero knowledge in public implementation"),
                         dict(name="Dataset", source=manifest.get("source"), sections="Archive MD5 " + manifest.get("archive_md5", "")),
                         dict(name="Measured run", source="manifest, checkpoints, audit records, proof artifacts and classification outputs", sections="This run only")])


def export_excel(output: Path, *, render=True) -> Path:
    output = Path(output).resolve()
    data = collect_report_data(output)
    payload = output / "report_data.json"
    payload.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    node = RUNTIME / "node/bin/node.exe"
    modules = RUNTIME / "node/node_modules"
    if not node.is_file() or not modules.is_dir():
        raise RuntimeError("Bundled spreadsheet runtime is unavailable; measured report_data.json has been preserved")
    workspace = ROOT / ".tools/report_runtime"
    workspace.mkdir(parents=True, exist_ok=True)
    junction = workspace / "node_modules"
    if not junction.exists():
        try:
            subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(modules)], check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Cannot link bundled spreadsheet libraries into .tools/report_runtime; measured report_data.json is preserved") from exc
    builder = workspace / "build_cifar_report.mjs"
    shutil.copyfile(ROOT / "scripts/build_cifar_report.mjs", builder)
    target = output / "experiment_statistics.xlsx"
    arguments = [str(node), str(builder), str(payload), str(target)]
    if render:
        arguments.append("--render")
    try:
        subprocess.run(arguments, check=True, cwd=workspace)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Excel export failed; all measured JSON/CSV data has been preserved. Re-run export_excel to retry.") from exc
    return target
