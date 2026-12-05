"""Threshold, paired initialization, and new training-relation regressions."""

from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.defenses.sampling import ThresholdVerificationSelector
from src.experiments.non_iid_comparison import PairedExperiment, classification, digest, main, read_config
from run_non_iid_study import study_jobs
from src.models.classifier_calibration import (
    CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE, CalibratedClassifier, HEAD_START,
    CalibrationStepTrace, aggregate_prototypes, class_prototypes, encoder_features, synthetic_features,
)
from src.models.vgg11_fixedpoint import CifarCompactVGG11, SCALE
from src.proofs.cifar_nova import CifarNovaBackend
from src.proofs.committed_training import evaluate_native, register_native, train_native
from src.proofs.vgg11_protocol import make_challenge


class ThresholdTests(unittest.TestCase):
    def test_inclusive_threshold_has_no_fixed_client_limit(self):
        selector = ThresholdVerificationSelector(8)
        self.assertEqual(selector.select({i: 0.5 for i in range(8)})[0], list(range(8)))
        self.assertEqual(selector.select({i: 0.49 for i in range(8)})[0], [])
        below = ThresholdVerificationSelector(8, direction="below")
        self.assertEqual(below.select({0: 0.5, 1: 0.51})[0], [0])

    def test_pass_history_is_optional_and_failure_is_forced(self):
        selector = ThresholdVerificationSelector(8, use_verification_history=True)
        selector.update_after_verification({0: True, 1: False})
        selected, scores = selector.select({0: 0.8, 1: 0.1})
        self.assertEqual(selected, [1])
        self.assertAlmostEqual(scores[0], 0.48)
        plain = ThresholdVerificationSelector(8, use_verification_history=False)
        plain.update_after_verification({0: True})
        self.assertEqual(plain.select({0: 0.8})[0], [0])

    def test_bad_scores_rejected(self):
        for scores in ({8: 1.0}, {0: float("nan")}, {0: -1.0}):
            with self.assertRaises(ValueError):
                ThresholdVerificationSelector(8).select(scores)


class CalibrationTests(unittest.TestCase):
    def test_calibration_trace_reports_the_head_loss(self):
        params = [0] * 1166
        params[HEAD_START] = SCALE
        features = np.zeros(3072, dtype=np.int64)
        features[0] = SCALE
        trace = CalibratedClassifier(params=params).train_step(features, 0)
        self.assertEqual(trace.loss, 0.0)

    def test_equal_client_prototype_weighting_and_balanced_draws(self):
        prototypes = {0: {0: [0.0] * 16}, 1: {0: [2.0] * 16, 1: [3.0] * 16}}
        statistics = aggregate_prototypes(prototypes)
        self.assertEqual(statistics[0]["mean"], [1.0] * 16)
        self.assertEqual(statistics[0]["variance"], [1.0] * 16)
        a, labels = synthetic_features(statistics, 3, 7)
        b, _ = synthetic_features(statistics, 3, 7)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.bincount(labels), [3, 3])
        self.assertTrue(np.all(a[:, 16:] == 0))

    def test_only_classifier_changes_and_initializations_match(self):
        initial = CifarCompactVGG11(7).get_flat_params()
        model = CalibratedClassifier(params=initial)
        x = np.zeros(3072, dtype=np.int64)
        x[:16] = SCALE // 2
        trace = model.train_step(x, 3)
        after = model.get_flat_params()
        self.assertEqual(initial[:HEAD_START], after[:HEAD_START])
        self.assertNotEqual(initial[HEAD_START:], after[HEAD_START:])
        self.assertEqual(trace.loss, CalibrationStepTrace.from_dict(trace.to_dict()).loss)
        self.assertGreater(trace.loss, 0)
        self.assertEqual(digest(initial), digest(CifarCompactVGG11(7).get_flat_params()))


class ExecutionTests(unittest.TestCase):
    def test_study_pairs_are_distinct_with_per_round_validation(self):
        _, jobs = study_jobs("configs/non_iid_study.json")
        self.assertEqual(len(jobs), 10)
        self.assertEqual(len({j["config"]["output_dir"] for j in jobs}), 10)
        self.assertEqual(len({(j["config"]["seed"], j["config"]["dirichlet_alpha"]) for j in jobs}), 10)
        for job in jobs:
            self.assertEqual(job["config"]["evaluation_interval"], 1)
            self.assertEqual(job["config"]["num_clients"], 8)
            self.assertIsNone(job["config"]["initial_model_path"])

    def test_interrupt_records_saved_rounds_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text(json.dumps({"output_dir": str(root), "export_excel": False}))
            for condition in ("baseline", "calibrated"):
                (root / condition).mkdir()
                (root / condition / "checkpoint.json").write_text(json.dumps({"completed_rounds": 2}))
            with patch("src.experiments.non_iid_comparison.PairedExperiment") as experiment:
                experiment.return_value.run.side_effect = KeyboardInterrupt
                self.assertEqual(main(["--config", str(config), "--resume"]), 130)
            self.assertFalse((root / "run.lock").exists())
            status = json.loads((root / "status.json").read_text())
            self.assertEqual(status["state"], "interrupted")
            self.assertEqual(status["completed_rounds"], {"baseline": 2, "calibrated": 2})


@unittest.skipUnless(Path("native/zkvfl-prover/target/release/vgg11-calibration-prover.exe").is_file(), "native profiles must be built")
class NativeTrainingTests(unittest.TestCase):
    @unittest.skipUnless(Path("native/zkvfl-prover/target/release/vgg11-calibration-compact-prover.exe").is_file(), "compact profile must be built")
    def test_every_round_accuracy_and_honest_records_survive_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = read_config("configs/non_iid_smoke.json")
            cfg.update(output_dir=directory, export_excel=False, cpu_threads=2,
                       calibration_proof_profile=COMPACT_CALIBRATION_PROFILE)
            PairedExperiment(cfg, until_round=1).run()
            PairedExperiment(cfg, resume=True, until_round=2).run()
            hashes = []
            for condition in ("baseline", "calibrated"):
                state = json.loads((Path(directory) / condition / "checkpoint.json").read_text())
                self.assertEqual(state["completed_rounds"], 2)
                self.assertEqual([r["round"] for r in state["rounds"]], [0, 1, 2])
                for row in state["rounds"]:
                    self.assertIsInstance(row["validation_accuracy"], float)
                    self.assertIsInstance(row["validation_loss"], float)
                self.assertEqual(len(state["clients"]), 16)
                self.assertTrue(all(r["actually_malicious"] is False for r in state["clients"]))
                if condition == "calibrated":
                    self.assertTrue(all(r["calibration_applied"] for r in state["clients"] if r["round"] == 2))
                hashes.append(state["initial_model_sha256"])
            self.assertEqual(hashes[0], hashes[1])

    def test_native_training_matches_python_and_replay_checks_both_relations(self):
        rng = np.random.default_rng(21)
        for model_type in (CifarCompactVGG11, CalibratedClassifier):
            with self.subTest(profile=model_type.profile), CifarNovaBackend(profile=model_type.profile) as backend:
                x = rng.integers(-SCALE, SCALE, (3, 3072), dtype=np.int64)
                if model_type is CalibratedClassifier:
                    x[:, 16:] = 0
                y = np.asarray([1, 4, 7], dtype=np.int64)
                private = register_native(backend, 0, x, y)
                model = model_type(7)
                initial = model.get_flat_params()
                schedule = (2, 0, 1) * 43
                gradient_sum = np.zeros(len(initial), dtype=np.int64)
                for step, sample in enumerate(schedule):
                    model.train_step(x[sample], int(y[sample]), sample_id=sample, step_index=step)
                    gradient_sum += model.last_gradients
                submission, response = train_native(backend, private, initial, schedule, 1, prototypes=model_type is CifarCompactVGG11)
                self.assertEqual(list(submission.final_params), model.get_flat_params())
                self.assertEqual(private.trace_provider([128])[0].after_params, tuple(model.get_flat_params()))
                np.testing.assert_array_equal(response["gradient_sum"], gradient_sum)
                if model_type is CifarCompactVGG11:
                    expected_prototypes = class_prototypes(encoder_features(model.get_flat_params(), x), y)
                    for label, values in expected_prototypes.items():
                        np.testing.assert_allclose(response["prototypes"][str(label)], values, atol=1e-15)
                expected, indices = make_challenge(backend, private.registration, submission, global_params=initial,
                    round_index=1, expected_schedule=schedule, selected_layers=["fc3"], selected_samples=[0], rng=rng)
                witnesses = private.proof_witnesses(indices)
                self.assertTrue(backend.check(expected, witnesses)["valid"])
                changed = deepcopy(witnesses)
                changed[0]["trace"]["after_params"][HEAD_START] += 1
                self.assertFalse(backend.check(expected, changed)["valid"])
                if model_type is CifarCompactVGG11:
                    register_native(backend, 100, x, y, evaluation=True)
                    measured = classification(evaluate_native(backend, 100, np.asarray(initial)))
                    loss, accuracy = CifarCompactVGG11(params=initial).evaluate(x, y)
                    self.assertAlmostEqual(measured["loss"], loss)
                    self.assertAlmostEqual(measured["accuracy"], accuracy)


if __name__ == "__main__":
    unittest.main()
