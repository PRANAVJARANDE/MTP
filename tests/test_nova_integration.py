"""Real cryptographic tests. Opt in with ZKVFL_RUN_ZK_TESTS=1 after building."""

import base64
from copy import deepcopy
import json
import os
import unittest

import numpy as np

from src.models.fixedpoint_cnn import FixedPointCNN
from src.proofs.nova import NovaBackend, PROFILE, ProofGenerationError
from src.proofs.training_protocol import commit_training, make_challenge, register_dataset


@unittest.skipUnless(os.environ.get("ZKVFL_RUN_ZK_TESTS") == "1", "set ZKVFL_RUN_ZK_TESTS=1 to run native Nova proofs")
class NativeNovaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = NovaBackend()
        cls.images = np.asarray([
            [-90, 10, 150, 120, -50, 50, 200, -30, 40, 150, -100, 60, 200, 10, -80, 90],
            [100, -90, 60, 70, 20, 10, -30, 80, -50, 110, 60, 30, 90, -10, 40, 120],
        ], dtype=np.int64)
        cls.labels = np.asarray([0, 1], dtype=np.int64)
        cls.model = FixedPointCNN(seed=11)
        cls.initial = cls.model.get_flat_params()
        cls.private = register_dataset(cls.backend, 0, cls.images, cls.labels)
        traces = cls.model.train(cls.images, cls.labels)
        cls.submission = commit_training(cls.backend, cls.private, 1, traces)
        cls.expected, cls.steps = make_challenge(
            cls.backend, cls.private.registration, cls.submission,
            global_params=cls.initial, round_index=1, expected_schedule=(0, 1),
            selected_layers=("conv", "fc"), selected_samples=(0, 1),
            rng=np.random.default_rng(3), nonce="independent-test-server-challenge",
        )
        cls.witnesses = cls.private.proof_witnesses(cls.steps)
        cls.proof = cls.backend.prove(cls.expected, cls.witnesses)

    @classmethod
    def tearDownClass(cls):
        cls.backend.close()

    def test_honest_two_sample_recursive_compressed_proof(self):
        self.assertTrue(self.backend.verify(self.expected, self.proof))
        self.assertEqual(self.proof["steps"], 2)
        self.assertEqual(self.proof["profile"], PROFILE)
        self.assertEqual(len(base64.b64decode(self.proof["proof"])), self.proof["proof_bytes"])

    def test_server_context_commitments_and_sample_ids_are_bound(self):
        altered = deepcopy(self.expected)
        altered["context"] = str(int(altered["context"]) + 1)
        self.assertFalse(self.backend.verify(altered, self.proof))
        for field in ["data_commit", "before_commit", "after_commit", "step_index", "sample_id"]:
            with self.subTest(field=field):
                altered = deepcopy(self.expected)
                value = altered["queue"][0][field]
                altered["queue"][0][field] = str(int(value) + 1) if isinstance(value, str) else value + 1
                self.assertFalse(self.backend.verify(altered, self.proof))

    def test_reordered_or_truncated_challenges_reject(self):
        altered = deepcopy(self.expected)
        altered["queue"].reverse()
        self.assertFalse(self.backend.verify(altered, self.proof))
        shorter = deepcopy(self.expected)
        shorter["queue"] = shorter["queue"][:1]
        self.assertFalse(self.backend.verify(shorter, self.proof))

    def test_proof_corruption_and_wrong_profile_reject(self):
        for text in ["invalid!", "", base64.b64encode(b"not a SNARK").decode()]:
            corrupted = dict(self.proof, proof=text)
            self.assertFalse(self.backend.verify(self.expected, corrupted))
        self.assertFalse(self.backend.verify(self.expected, dict(self.proof, profile="hash-simulator")))
        self.assertFalse(self.backend.verify(self.expected, dict(self.proof, profile="tiny-cnn-q256-v1")))
        self.assertFalse(self.backend.verify(self.expected, None))

    def test_public_artifact_contains_no_private_witness_fields(self):
        artifact = json.loads(json.dumps(self.proof))
        self.assertEqual(set(artifact), {"profile", "proof", "steps", "proof_bytes", "constraints"})
        expected = json.loads(json.dumps(self.expected))
        self.assertEqual(set(expected), {"context", "masks", "queue"})

    def test_private_opening_substitution_cannot_generate_proof(self):
        witnesses = deepcopy(self.witnesses)
        witnesses[0]["trace"]["input"][0] += 1
        with self.assertRaises(ProofGenerationError):
            self.backend.prove(self.expected, witnesses)


if __name__ == "__main__":
    unittest.main()
