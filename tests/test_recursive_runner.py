"""Server-policy regression tests; this backend never creates a fake ZK proof."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.config.zkvfl_config import ZKVFLConfig
from src.experiments.recursive_zk_runner import RecursiveZKExperiment, ROOT, validate_profile
from src.proofs.nova import PROFILE, ProofGenerationError


class RejectingBackend:
    """Test-only deterministic commitment IDs; every proof operation fails."""

    def commit_batch(self, items):
        return tuple(str(int(hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest(), 16)) for item in items)

    def prove(self, expected, witnesses):
        raise ProofGenerationError("deliberate test witness rejection")

    def verify(self, expected, proof):
        return False


class RunnerPolicyTests(unittest.TestCase):
    def test_all_failed_proofs_keep_previous_global_model_and_force_clients(self):
        config = ZKVFLConfig()
        with tempfile.TemporaryDirectory() as directory:
            config = replace(config, output_dir=Path(directory))
            experiment = RecursiveZKExperiment(config, "zkvfl", RejectingBackend())
            before = experiment.model.get_flat_params()
            stale_proof = experiment.output / "round-001-client-000.proof.json"
            stale_proof.write_text('{"proof":"older passing run"}', encoding="utf-8")
            metric = experiment._round(1)
            self.assertEqual(experiment.model.get_flat_params(), before)
            self.assertEqual(metric.accepted_clients, "")
            self.assertEqual(metric.rejected_clients, "0 1")
            self.assertEqual(experiment.sampler.forced_clients, {0, 1})
            self.assertEqual(metric.proof_count, 0)
            self.assertEqual(metric.proof_size_bytes, 0)
            self.assertFalse(stale_proof.exists())
            self.assertEqual(experiment.output, config.output_dir / PROFILE / "zkvfl")
            self.assertEqual(metric.profile, PROFILE)

    def test_incompatible_float_cnn_profile_cannot_silently_use_real_zk_label(self):
        config = ZKVFLConfig()
        for changed in [dict(image_size=10), dict(conv_filters=5), dict(num_classes=4), dict(batch_size=2), dict(learning_rate=0.015)]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_profile(replace(config, **changed))

    def test_profile_error_lists_all_conflicting_values(self):
        changed = dict(image_size=10, conv_filters=5, num_classes=4, batch_size=32, learning_rate=0.015)
        with self.assertRaises(ValueError) as caught:
            validate_profile(replace(ZKVFLConfig(), **changed))
        for name, value in changed.items():
            self.assertIn(f"{name}={value}", str(caught.exception))

    def test_editing_experiment_scale_preserves_valid_proof_profile(self):
        validate_profile(replace(
            ZKVFLConfig(), num_clients=10, num_malicious_clients=3,
            selected_clients_per_round=5, num_rounds=8,
            train_samples=2000, test_samples=600, proof_sample_count=6,
        ))

    def test_cli_reports_invalid_config_without_starting_prover_or_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "invalid.json"
            config_path.write_text(json.dumps({
                "image_size": 10, "conv_filters": 5, "num_classes": 4,
                "batch_size": 32, "learning_rate": 0.015,
            }), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "run_zkvfl.py"), "--config", str(config_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)
            self.assertNotIn("Nova setup", result.stderr)
            for name in ["image_size", "conv_filters", "num_classes", "batch_size", "learning_rate"]:
                self.assertIn(name, result.stderr)


if __name__ == "__main__":
    unittest.main()
