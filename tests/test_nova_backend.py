"""Prover profile handshake: stale executables must fail before witness upload."""

import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from src.proofs.nova import PROFILE, NovaBackend, ProverUnavailable


def worker(responses):
    process = Mock()
    process.poll.return_value = None
    process.wait.return_value = 0
    process.stdout = io.StringIO("".join(json.dumps(value) + "\n" for value in responses))
    return process


class ProverProfileTests(unittest.TestCase):
    def test_stale_binary_is_closed_before_any_private_request(self):
        process = worker([{"profile": "tiny-cnn-q256-v1"}])
        with patch.object(Path, "is_file", return_value=True), patch(
            "src.proofs.nova.subprocess.Popen", return_value=process,
        ):
            with self.assertRaisesRegex(ProverUnavailable, "Rebuild"):
                NovaBackend("test-worker")
        self.assertEqual(process.stdin.write.call_count, 1)
        self.assertEqual(json.loads(process.stdin.write.call_args.args[0]), {"op": "info"})
        process.stdin.close.assert_called_once()
        process.wait.assert_called_once()

    def test_matching_profile_allows_later_requests(self):
        process = worker([{"profile": PROFILE}, {"commitments": ["123"]}])
        with patch.object(Path, "is_file", return_value=True), patch(
            "src.proofs.nova.subprocess.Popen", return_value=process,
        ):
            with NovaBackend("test-worker") as backend:
                self.assertEqual(backend.commit_batch([{"domain": "data", "salt": "0", "values": [1]}]), ("123",))
        requests = [json.loads(call.args[0]) for call in process.stdin.write.call_args_list]
        self.assertEqual([request["op"] for request in requests], ["info", "commit_batch"])


if __name__ == "__main__":
    unittest.main()
