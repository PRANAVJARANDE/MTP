"""Native-process boundary tests and opt-in genuine VGG11 Nova proofs.

The mock worker tests exercise transport and serialization only. They make no
claim that the test-only token is a proof. The opt-in class uses the real Rust
Nova/IPA/Spartan worker with no mocked proving or verification operation.
"""

import base64
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.models.vgg11_fixedpoint import CifarCompactVGG11, LAYER_INDICES, PARAMETER_COUNT, PROFILE
from src.proofs.cifar_nova import (
    CifarNovaBackend, ProofGenerationError, ProverUnavailable, context_scalar,
)
from src.proofs.vgg11_protocol import commit_training, make_challenge, register_dataset


def worker(responses):
    process = Mock()
    process.poll.return_value = None
    process.wait.return_value = 0
    process.stdout = io.StringIO("".join(json.dumps(value) + "\n" for value in responses))
    return process


def statement():
    return {
        "context": "123", "masks": [True] * len(LAYER_INDICES), "circuit_profile": PROFILE,
        "queue": [{"sample_id": 0, "step_index": 0, "data_commit": "1", "before_commit": "2", "after_commit": "3"}],
    }


class VGG11NovaBoundaryTests(unittest.TestCase):
    def open_mock_worker(self, responses):
        process = worker(responses)
        path_patch = patch.object(Path, "is_file", return_value=True)
        popen_patch = patch("src.proofs.cifar_nova.subprocess.Popen", return_value=process)
        path_patch.start()
        popen_patch.start()
        self.addCleanup(path_patch.stop)
        self.addCleanup(popen_patch.stop)
        return process

    def test_wrong_or_missing_profile_closes_worker_before_private_request(self):
        for response in ({"profile": "tiny-cnn-q256-v2"}, {}, {"profile": PROFILE, "error": "bad-worker"}):
            with self.subTest(response=response):
                process = self.open_mock_worker([response])
                with self.assertRaisesRegex(ProverUnavailable, "Rebuild"):
                    CifarNovaBackend("test-worker")
                self.assertEqual(process.stdin.write.call_count, 1)
                self.assertEqual(json.loads(process.stdin.write.call_args.args[0]), {"op": "info"})
                process.stdin.close.assert_called_once()
                process.wait.assert_called_once()

    def test_matching_handshake_exposes_info_then_allows_commitment_requests(self):
        process = self.open_mock_worker([{"profile": PROFILE, "parameters": PARAMETER_COUNT}, {"commitments": ["123"]}])
        with CifarNovaBackend("test-worker") as backend:
            self.assertEqual(backend.info["parameters"], PARAMETER_COUNT)
            self.assertEqual(backend.commit_batch([{"domain": "data", "salt": "0", "values": [1]}]), ("123",))
        self.assertEqual([json.loads(call.args[0])["op"] for call in process.stdin.write.call_args_list], ["info", "commit_batch"])

    def test_stderr_is_inherited_for_long_cpu_operations_and_close_is_idempotent(self):
        process = self.open_mock_worker([{"profile": PROFILE}])
        with patch("src.proofs.cifar_nova.subprocess.Popen", return_value=process) as popen:
            backend = CifarNovaBackend("test-worker")
            self.assertIsNone(popen.call_args.kwargs["stderr"])
            backend.close()
            backend.close()
            process.stdin.close.assert_called_once()

    def test_nonexistent_executable_fails_without_fallback(self):
        with patch.object(Path, "is_file", return_value=False), self.assertRaises(ProverUnavailable):
            CifarNovaBackend("absent-worker")

    def test_malformed_commitment_response_or_native_error_rejects(self):
        for response in ({"commitments": []}, {"commitments": [123]}, {"commitments": ["not-a-field"]}):
            with self.subTest(response=response):
                self.open_mock_worker([{"profile": PROFILE}, response])
                with CifarNovaBackend("test-worker") as backend, self.assertRaises(ProverUnavailable):
                    backend.commit_batch([{"domain": "data", "salt": "0", "values": [1]}])
        self.open_mock_worker([{"profile": PROFILE}, {"error": "bad input"}])
        with CifarNovaBackend("test-worker") as backend, self.assertRaises(ProofGenerationError):
            backend.commit_batch([{"domain": "data", "salt": "0", "values": [1]}])

    def test_proof_response_allowlist_exports_only_native_payload_and_metrics(self):
        # This token tests transport only; real proof correctness is below.
        response = {
            "profile": PROFILE, "proof": "TEST-ONLY-TRANSPORT-TOKEN", "steps": 1,
            "proof_bytes": 23, "constraints": 456,
            "setup_seconds": 1.25, "prove_seconds": 3.5,
            "witnesses": "MUST-NOT-BE-EXPORTED", "expected": "MUST-NOT-BE-EXPORTED",
        }
        self.open_mock_worker([{"profile": PROFILE}, response])
        with CifarNovaBackend("test-worker") as backend:
            artifact = backend.prove(statement(), [{"trace": "TEST-ONLY-BOUNDARY"}])
        self.assertEqual(set(artifact), {"profile", "proof", "steps", "proof_bytes", "constraints", "setup_seconds", "prove_seconds"})
        self.assertEqual(artifact["prove_seconds"], 3.5)
        self.assertNotIn("MUST-NOT-BE-EXPORTED", json.dumps(artifact))

    def test_proof_generation_fails_closed_for_native_rejection_or_bad_metadata(self):
        base = {"proof": "TEST-ONLY-TRANSPORT-TOKEN", "steps": 1, "proof_bytes": 23, "constraints": 456}
        for response in ({"error": "unsatisfied constraint"}, {**base, "steps": 2}, {**base, "constraints": 0}, {**base, "prove_seconds": -1}, {**base, "prove_seconds": float("nan")}, {**base, "profile": "another-profile"}):
            with self.subTest(response=response):
                self.open_mock_worker([{"profile": PROFILE}, response])
                with CifarNovaBackend("test-worker") as backend, self.assertRaises((ProofGenerationError, ProverUnavailable)):
                    backend.prove(statement(), [{}])

    def test_verifier_sends_only_independent_expected_statement_and_payload(self):
        process = self.open_mock_worker([{"profile": PROFILE}, {"valid": True, "verify_seconds": 2.5}])
        proof = {"profile": PROFILE, "proof": "TEST-ONLY-TRANSPORT-TOKEN", "steps": 1, "expected": {"context": "prover-chosen"}}
        expected = statement()
        with CifarNovaBackend("test-worker") as backend:
            self.assertTrue(backend.verify(expected, proof))
            self.assertEqual(backend.last_verify_seconds, 2.5)
        request = json.loads(process.stdin.write.call_args.args[0])
        self.assertEqual(request, {"op": "verify", "expected": expected, "proof": proof["proof"]})
        self.assertNotIn("prover-chosen", json.dumps(request))

    def test_profile_step_count_and_malformed_artifacts_reject_before_native_call(self):
        process = self.open_mock_worker([{"profile": PROFILE}])
        with CifarNovaBackend("test-worker") as backend:
            for proof in (None, {}, {"profile": "tiny-cnn-q256-v2", "steps": 1, "proof": "token"}, {"profile": PROFILE, "steps": 2, "proof": "token"}, {"profile": PROFILE, "steps": True, "proof": "token"}, {"profile": PROFILE, "steps": 1, "proof": ""}):
                with self.subTest(proof=proof):
                    self.assertFalse(backend.verify(statement(), proof))
            for masks in ([True, True], [1] * len(LAYER_INDICES), [False] * len(LAYER_INDICES)):
                malformed = {**statement(), "masks": masks}
                self.assertFalse(backend.verify(malformed, {"profile": PROFILE, "steps": 1, "proof": "token"}))
            for profile in (None, "cifar10-cnn-q256-v1"):
                with self.subTest(circuit_profile=profile):
                    malformed = dict(statement(), circuit_profile=profile)
                    self.assertFalse(backend.verify(malformed, {"profile": PROFILE, "steps": 1, "proof": "token"}))
                    with self.assertRaises(ValueError):
                        backend.prove(malformed, [{}])
            with self.assertRaises(ValueError):
                backend.prove(statement(), [])
        self.assertEqual(process.stdin.write.call_count, 1)

    def test_native_verification_error_and_nonboolean_success_fail_closed(self):
        for response in ({"error": "malformed proof"}, {"valid": 1}, {"valid": "true"}, {"valid": False}):
            with self.subTest(response=response):
                self.open_mock_worker([{"profile": PROFILE}, response])
                with CifarNovaBackend("test-worker") as backend:
                    self.assertFalse(backend.verify(statement(), {"profile": PROFILE, "steps": 1, "proof": "token"}))

    def test_native_checker_is_explicitly_diagnostic_and_errors_are_not_proofs(self):
        self.open_mock_worker([{"profile": PROFILE}, {"satisfied": True, "constraints": 456}, {"error": "unsatisfied"}])
        with CifarNovaBackend("test-worker") as backend:
            self.assertTrue(backend.check(statement(), [{}])["satisfied"])
            with self.assertRaises(ProofGenerationError):
                backend.check(statement(), [{}])

    def test_context_digest_uses_the_vgg11_profile_and_canonical_key_order(self):
        digest = hashlib.sha256(f'{PROFILE}|{{"a":1,"b":2}}'.encode("utf-8")).digest()
        self.assertEqual(context_scalar({"b": 2, "a": 1}), str(int.from_bytes(digest[:31], "big")))


@unittest.skipUnless(os.environ.get("ZKVFL_RUN_VGG11_ZK_TESTS") == "1", "set ZKVFL_RUN_VGG11_ZK_TESTS=1 for genuine VGG11 Nova proofs")
class GenuineVGG11NovaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = CifarNovaBackend()
        cls.addClassCleanup(cls.backend.close)
        scale = CifarCompactVGG11.scale // 8
        cls.images = np.random.default_rng(22).integers(-scale, scale, (2, 3, 32, 32), dtype=np.int64)
        cls.labels = np.array([3, 7], dtype=np.int64)
        cls.model = CifarCompactVGG11(seed=11)
        cls.initial = cls.model.get_flat_params()
        cls.private = register_dataset(cls.backend, 0, cls.images, cls.labels)
        traces = tuple(cls.model.train_step(cls.images[index], int(cls.labels[index]), sample_id=index, step_index=index) for index in range(2))
        cls.submission = commit_training(cls.backend, cls.private, 1, traces, retain_traces=True)
        cls.expected, cls.steps = make_challenge(
            cls.backend, cls.private.registration, cls.submission,
            global_params=cls.initial, round_index=1, expected_schedule=(0, 1),
            selected_layers=("conv7",), selected_samples=(0, 1),
            rng=np.random.default_rng(3), nonce="independent-vgg11-native-test-server",
        )
        cls.witnesses = cls.private.proof_witnesses(cls.steps)
        cls.proof = cls.backend.prove(cls.expected, cls.witnesses)

    def test_genuine_two_step_compressed_proof(self):
        self.assertTrue(self.backend.verify(self.expected, self.proof))
        self.assertEqual(self.proof["steps"], 2)
        self.assertEqual(self.proof["profile"], PROFILE)
        self.assertEqual(len(base64.b64decode(self.proof["proof"], validate=True)), self.proof["proof_bytes"])

    def test_public_statement_context_commitments_and_indices_are_bound(self):
        altered = deepcopy(self.expected)
        altered["context"] = str(int(altered["context"]) + 1)
        self.assertFalse(self.backend.verify(altered, self.proof))
        for field in ("data_commit", "before_commit", "after_commit", "step_index", "sample_id"):
            altered = deepcopy(self.expected)
            value = altered["queue"][0][field]
            altered["queue"][0][field] = str(int(value) + 1) if isinstance(value, str) else value + 1
            with self.subTest(field=field):
                self.assertFalse(self.backend.verify(altered, self.proof))
        # Changing a layer mask creates another circuit shape and a second
        # expensive key setup; native circuit tests separately cover all masks.
        for field, value in (("profile", "tiny-cnn-q256-v2"), ("steps", 1)):
            with self.subTest(field=field):
                self.assertFalse(self.backend.verify(self.expected, dict(self.proof, **{field: value})))

    def test_reordered_challenge_and_corrupted_proof_reject(self):
        altered = deepcopy(self.expected)
        altered["queue"].reverse()
        self.assertFalse(self.backend.verify(altered, self.proof))
        corrupted = bytearray(base64.b64decode(self.proof["proof"], validate=True))
        corrupted[len(corrupted) // 2] ^= 1
        for payload in ("invalid!", "", base64.b64encode(b"not a SNARK").decode(), base64.b64encode(corrupted).decode()):
            self.assertFalse(self.backend.verify(self.expected, dict(self.proof, proof=payload)))

    def test_private_input_label_update_and_salt_substitution_reject(self):
        for field in ("input", "after_params", "label", "data_salt", "before_salt", "after_salt"):
            witnesses = deepcopy(self.witnesses)
            if field in ("input", "after_params"):
                witnesses[0]["trace"][field][0] += 1
            elif field == "label":
                witnesses[0]["trace"]["label"] = (witnesses[0]["trace"]["label"] + 1) % 10
            else:
                witnesses[0][field] = str(int(witnesses[0][field]) + 1)
            with self.subTest(field=field):
                self.assertFalse(self.backend.check(self.expected, witnesses)["valid"])
        # Rejected constraints must not print into or desynchronize JSON I/O.
        self.assertTrue(self.backend.verify(self.expected, self.proof))

    def test_recommitted_forged_selected_update_rejects_actual_proving(self):
        # Recompute the forged checkpoint opening so rejection must come from
        # CNN/SGD constraints, rather than merely a mismatched commitment.
        witnesses = deepcopy(self.witnesses)
        expected = deepcopy(self.expected)
        witnesses[0]["trace"]["after_params"][LAYER_INDICES["conv7"][0]] += 1
        trace = witnesses[0]["trace"]
        commitment = self.backend.commit_batch([{
            "domain": "checkpoint", "salt": witnesses[0]["after_salt"],
            "values": [trace["step_index"] + 1] + trace["after_params"],
        }])[0]
        expected["queue"][0]["after_commit"] = commitment
        self.assertFalse(self.backend.check(expected, witnesses)["valid"])
        with self.assertRaises(ProofGenerationError):
            self.backend.prove(expected, witnesses)

    def test_export_contains_no_private_training_witness(self):
        self.assertEqual(set(self.proof), {"profile", "proof", "steps", "proof_bytes", "constraints", "setup_seconds", "prove_seconds"})
        self.assertEqual(set(self.expected), {"context", "masks", "queue", "circuit_profile"})
        serialized = json.dumps(self.proof)
        self.assertNotIn('"trace"', serialized)
        self.assertNotIn('"input"', serialized)


if __name__ == "__main__":
    unittest.main()
