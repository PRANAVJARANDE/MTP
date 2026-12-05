"""Metric definitions and report collection without substituting any proof."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.experiments.cifar_reporting import classification_stats, collect_report_data
from src.models.vgg11_fixedpoint import PROFILE


class PredictionFixture:
    def predict(self, images):
        return np.array([0, 0, 1, 2])

    def evaluate(self, images, labels):
        return 0.25, 0.75


class CifarReportingTests(unittest.TestCase):
    def test_confusion_orientation_support_and_macro_zero_policy(self):
        stats = classification_stats(PredictionFixture(), np.zeros((4, 3, 8, 8)),
                                     np.array([0, 1, 1, 2]), [str(i) for i in range(10)])
        self.assertEqual(stats["sample_count"], 4)
        self.assertEqual(stats["confusion_matrix"][1][0], 1)
        self.assertEqual(stats["confusion_matrix"][0][1], 0)
        self.assertEqual(stats["per_class"][1]["support"], 2)
        self.assertEqual(stats["per_class"][1]["precision"], 1)
        self.assertEqual(stats["per_class"][1]["recall"], 0.5)
        self.assertEqual(stats["per_class"][9]["f1"], 0)
        self.assertAlmostEqual(stats["macro_recall"], 0.25)
        self.assertAlmostEqual(stats["macro_f1"], (2/3+2/3+1)/10)
        self.assertNotIn("SNARK verified", stats["proof_scope"])

    def test_collection_preserves_partial_state_and_no_proof_fabrication(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as name:
            root = Path(name)
            (root / "manifest.json").write_text(json.dumps({
                "config": {"num_clients": 2}, "profile": PROFILE}))
            group = root / "seed-7/zkvfl"
            group.mkdir(parents=True)
            (group / "checkpoint.json").write_text(json.dumps({"mode": "zkvfl", "seed": 7, "metrics": []}))
            (group / "round-001.audit.json").write_text(json.dumps([{
                "client_id": 1, "step_indices": [2], "accepted": False, "proof_bytes": 0}]))
            result = collect_report_data(root)
            self.assertFalse(result["completed"])
            self.assertEqual(result["audits"][0]["proof_artifact_bytes"], 0)
            self.assertIsNone(result["audits"][0]["native_prove_seconds"])
            self.assertFalse(result["audits"][0]["accepted"])
            self.assertEqual(result["evaluations"], [])


if __name__ == "__main__":
    unittest.main()
