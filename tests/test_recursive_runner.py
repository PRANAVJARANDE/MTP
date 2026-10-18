"""Server-policy regression tests; this backend never creates a fake ZK proof."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.config.zkvfl_config import load_zkvfl_config
from src.experiments.recursive_zk_runner import RecursiveZKExperiment, ROOT, validate_profile
from src.proofs.nova import ProofGenerationError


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
        config = load_zkvfl_config(ROOT / "configs" / "zkvfl_nova.json")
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

    def test_incompatible_float_cnn_profile_cannot_silently_use_real_zk_label(self):
        config = load_zkvfl_config(ROOT / "configs" / "zkvfl_nova.json")
        for changed in [dict(image_size=10), dict(conv_filters=5), dict(num_classes=4), dict(batch_size=2), dict(learning_rate=0.015)]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_profile(replace(config, **changed))


if __name__ == "__main__":
    unittest.main()
