"""Three calibrated rounds; identical witnesses benchmark separate vs joint proofs.

This is a proof-cost benchmark, not a threshold-selection experiment. All eight
clients train, and client 5 is deliberately audited in every benchmark round.
"""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.experiments.artifacts import write_json
from src.experiments.non_iid_comparison import PairedExperiment, classification, digest, layers, progress, read_config, write_csv
from src.models.classifier_calibration import CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE, aggregate_prototypes, synthetic_features
from src.proofs.cifar_nova import CifarNovaBackend
from src.proofs.committed_training import evaluate_native, register_native, train_native
from src.proofs.joint_nova import JointNovaBackend, joint_statement
from src.proofs.vgg11_protocol import make_challenge, training_schedule
from src.defenses.layer_selection import layer_importance_from_gradients, select_layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/joint_proof_benchmark/three_rounds")
    parser.add_argument("--rounds", type=int, choices=(2, 3), default=3)
    parser.add_argument("--mode", choices=("joint", "compact"), default="joint")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ["RAYON_NUM_THREADS"] = "4"
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "benchmark.json").exists():
        raise RuntimeError("choose a new benchmark output directory; existing measurements are preserved")
    saved_path = ROOT / "outputs/non_iid_study/honest_12h_pilot/alpha0.1_seed7/calibrated/checkpoint.json"
    saved = json.loads(saved_path.read_text())
    compact_mode = args.mode == "compact"
    reference = json.loads((ROOT / "outputs/joint_proof_benchmark/three_rounds/measurements.json").read_text()) if compact_mode else None
    cfg = read_config(ROOT / "configs/non_iid_12h_pair.json")
    cfg.update(output_dir=str(root / "training"), num_rounds=args.rounds, export_excel=False)
    experiment = PairedExperiment(cfg)
    global_params = saved["global_params"]
    statistics = {int(k): v for k, v in saved["statistics"].items()}
    if not statistics:
        raise RuntimeError("saved model has no calibration statistics")
    rows, rounds, checks = [], [], []
    metadata = dict(mode=args.mode, warm_start=str(saved_path), initial_sha256=digest(global_params), seed=cfg["seed"], dirichlet_alpha=cfg["dirichlet_alpha"], num_clients=8,
        training_images=len(experiment.y), validation_images=len(experiment.vy), rounds=args.rounds,
        calibration_every_round=True, audit_client=5, sampled_steps_per_stage=2,
        audit_policy="Forced client 5 audit for timing, not threshold-selected", cpu_threads=4,
        proof_scope="Same two sampled steps and selected image layers; fc3 calibration and original commitments. Statistics provenance remains outside circuits.")
    write_json(root / "benchmark.json", metadata)

    def save(state, **extra):
        write_json(root / "status.json", dict(state=state, **extra))
        write_json(root / "measurements.json", dict(metadata=metadata, proofs=rows, rounds=rounds, security_checks=checks))
        write_csv(root / "proof_costs.csv", rows)
        write_csv(root / "rounds.csv", rounds)

    with ExitStack() as stack:
        image_backend = stack.enter_context(CifarNovaBackend())
        head_backend = stack.enter_context(CifarNovaBackend(profile=COMPACT_CALIBRATION_PROFILE if compact_mode else CALIBRATION_PROFILE))
        control_backend = stack.enter_context(CifarNovaBackend(profile=CALIBRATION_PROFILE)) if compact_mode else None
        joint_backend = None if compact_mode else stack.enter_context(JointNovaBackend())
        private = {}
        for client, ids in enumerate(experiment.parts):
            progress(f"Registering full training dataset for C{client}")
            private[client] = register_native(image_backend, client, experiment.x[ids], experiment.y[ids])
        register_native(image_backend, 100, experiment.vx, experiment.vy, evaluation=True)
        for trial in range(1, args.rounds + 1):
            round_index = saved["completed_rounds"] + trial
            save("training", trial=trial)
            initial = list(global_params)
            finals, prototypes = {}, {}
            audit = None
            started = time.perf_counter()
            for client, ids in enumerate(experiment.parts):
                progress(f"Trial {trial}/{args.rounds}: C{client} image training AND calibration")
                schedule = training_schedule(len(ids), cfg["local_epochs"], cfg["seed"] + 1000 * round_index + client)
                submission, response = train_native(image_backend, private[client], initial, schedule, round_index, prototypes=True)
                intermediate = list(submission.final_params)
                prototypes[client] = {int(k): v for k, v in response["prototypes"].items()}
                sx, sy = synthetic_features(statistics, cfg["synthetic_samples_per_class"], cfg["seed"] + 100000 * round_index + client)
                head_private = register_native(head_backend, client, sx, sy)
                head_schedule = training_schedule(len(sy), cfg["calibration_epochs"], cfg["seed"] + 200000 * round_index + client)
                head_submission, _ = train_native(head_backend, head_private, intermediate, head_schedule, round_index)
                finals[client] = list(head_submission.final_params)
                if client == 5:
                    rng = np.random.default_rng(90000 + trial)
                    selected_layers = select_layers(layer_importance_from_gradients(layers(response["gradient_sum"])), cfg["layer_threshold"])
                    image_samples = rng.choice(len(ids), 2, replace=False).tolist()
                    head_samples = rng.choice(len(sy), 2, replace=False).tolist()
                    ie, ii = make_challenge(image_backend, private[client].registration, submission,
                        global_params=initial, round_index=round_index, expected_schedule=schedule,
                        selected_layers=selected_layers, selected_samples=image_samples, rng=rng)
                    rng_state = deepcopy(rng.bit_generator.state)
                    he, hi = make_challenge(head_backend, head_private.registration, head_submission,
                        global_params=intermediate, round_index=round_index, expected_schedule=head_schedule,
                        selected_layers=["fc3"], selected_samples=head_samples, rng=rng)
                    ce = None
                    if compact_mode:
                        rng.bit_generator.state = rng_state
                        ce, ci = make_challenge(control_backend, head_private.registration, head_submission,
                            global_params=intermediate, round_index=round_index, expected_schedule=head_schedule,
                            selected_layers=["fc3"], selected_samples=head_samples, rng=rng)
                        if ci != hi: raise RuntimeError("control sampled different calibration steps")
                    audit = (ie, private[client].proof_witnesses(ii), he, head_private.proof_witnesses(hi), ce)
            training_wall = time.perf_counter() - started
            ie, iw, he, hw, ce = audit
            expected = dict(image=ie, calibration=he) if compact_mode else joint_statement(ie, he)
            write_json(root / f"trial{trial}.joint.request.json", expected)
            if not (head_backend.check(he, hw) if compact_mode else joint_backend.check_joint(expected, iw, hw))["valid"]:
                raise RuntimeError("honest combined constraint check failed")
            # Recommit changed values so rejection exercises arithmetic and
            # frozen-encoder constraints, not merely a stale commitment.
            if trial == 1:
                for index, field in ((996, "classifier"), (0, "encoder")):
                    changed, statement = deepcopy(hw), deepcopy(expected)
                    trace = changed[0]["trace"]
                    trace["after_params"][index] += 1
                    statement["calibration"]["queue"][0]["after_commit"] = head_backend.commit_batch([dict(domain="checkpoint", salt=changed[0]["after_salt"], values=[trace["step_index"] + 1] + trace["after_params"])])[0]
                    rejected = not (head_backend.check(statement["calibration"], changed) if compact_mode else joint_backend.check_joint(statement, iw, changed))["valid"]
                    checks.append(dict(method="compact_separate" if compact_mode else "joint", test="recommitted_changed_" + field, rejected=rejected))
                    if not rejected: raise RuntimeError("modified calibration accepted: " + field)
            methods = (("shared_image", "compact_control", "compact_separate") if trial % 2 else ("shared_image", "compact_separate", "compact_control")) if compact_mode else ("separate", "joint") if trial % 2 else ("joint", "separate")
            for method in methods:
                if method == "shared_image": stages = (("image", image_backend, ie, iw),)
                elif method == "compact_control": stages = (("calibration", control_backend, ce, hw),)
                elif method == "compact_separate": stages = (("calibration", head_backend, he, hw),)
                else: stages = (("image", image_backend, ie, iw), ("calibration", head_backend, he, hw)) if method != "joint" else (("joint", joint_backend, expected, None),)
                for stage, backend, statement, witnesses in stages:
                    stem = f"trial{trial}.control_calibration" if method == "compact_control" else f"trial{trial}.{stage}"
                    write_json(root / f"{stem}.request.json", statement)
                    save("proving", trial=trial, method=method, stage=stage)
                    progress(f"Trial {trial}: {method}/{stage} proving START")
                    start = time.perf_counter()
                    proof = backend.prove_joint(statement, iw, hw) if method == "joint" else backend.prove(statement, witnesses)
                    generation = time.perf_counter() - start
                    start = time.perf_counter()
                    passed = backend.verify_joint(statement, proof) if method == "joint" else backend.verify(statement, proof)
                    verification = time.perf_counter() - start
                    if not passed: raise RuntimeError("real proof did not verify")
                    write_json(root / f"{stem}.proof.json", proof)
                    rows.append(dict(trial=trial, source_round=round_index, method=method, stage=stage, profile=proof["profile"],
                        generation_seconds=generation, setup_seconds=proof["setup_seconds"], proving_seconds=proof["prove_seconds"],
                        verification_seconds=verification, proof_bytes=proof["proof_bytes"], constraints=proof["constraints"],
                        image_layers=ie["masks"], audited_steps=4 if method == "joint" else 2, passed=True))
                    progress(f"Trial {trial}: {method}/{stage} PASS; proving={proof['prove_seconds']:.1f}s setup={proof['setup_seconds']:.1f}s")
                    if method == "joint":
                        altered = deepcopy(statement)
                        altered["calibration"]["context"] = str(int(altered["calibration"]["context"]) + 1)
                        context_rejected = not backend.verify_joint(altered, proof)
                        corrupt_rejected = not backend.verify_joint(statement, dict(proof, proof="AAAA"))
                        checks.extend([dict(trial=trial, method=method, test="changed_head_context", rejected=context_rejected), dict(trial=trial, method=method, test="corrupt_proof", rejected=corrupt_rejected)])
                        if not context_rejected or not corrupt_rejected: raise RuntimeError("joint proof tampering accepted")
                    elif compact_mode and stage == "calibration":
                        altered = deepcopy(statement)
                        altered["context"] = str(int(altered["context"]) + 1)
                        context_rejected = not backend.verify(altered, proof)
                        corrupt_rejected = not backend.verify(statement, dict(proof, proof="AAAA"))
                        checks.extend([dict(trial=trial, test="changed_head_context", rejected=context_rejected), dict(trial=trial, test="corrupt_proof", rejected=corrupt_rejected)])
                        if not context_rejected or not corrupt_rejected: raise RuntimeError("compact proof tampering accepted")
            weights = np.asarray([len(p) for p in experiment.parts], dtype=np.int64)
            values = np.asarray([finals[i] for i in range(8)], dtype=np.int64)
            global_params = ((values * weights[:, None]).sum(axis=0) // weights.sum()).tolist()
            statistics = aggregate_prototypes(prototypes)
            validation = classification(evaluate_native(image_backend, 100, global_params))
            if reference is not None:
                expected_round = reference["rounds"][trial - 1]
                if digest(global_params) != expected_round["global_sha256"] or validation["accuracy"] != expected_round["validation_accuracy"]:
                    raise RuntimeError("compact proof arm changed the training trajectory")
            rounds.append(dict(trial=trial, source_round=round_index, calibration_clients=8, training_seconds=training_wall,
                validation_accuracy=validation["accuracy"], validation_loss=validation["loss"], global_sha256=digest(global_params)))
            write_json(root / "training_checkpoint.json", dict(global_params=global_params, statistics=statistics, completed_trials=trial))
            save("round_completed", trial=trial)
    save("completed", completed_trials=args.rounds)
    progress(f"All {args.rounds} calibrated benchmark rounds completed: {root}")


if __name__ == "__main__":
    main()
