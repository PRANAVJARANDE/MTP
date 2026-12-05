"""Fail-closed Python boundary for the compact VGG11 Nova prover.

Private witnesses travel only to the local native worker. The verifier supplies
its own frozen statement; a proof artifact never supplies its own statement.
The worker inherits stderr so a long CPU proof cannot fill an unread pipe.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

from src.models.vgg11_fixedpoint import LAYER_INDICES, PROFILE as VGG_PROFILE
from src.models.classifier_calibration import CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE
from src.proofs.nova import ProofGenerationError, ProverUnavailable


ROOT = Path(__file__).resolve().parents[2]
MAX_AUDIT_STEPS = 8
JOINT_PROFILE = "cifar10-vgg11-joint-q65536-v1"


def context_scalar(public_context: dict[str, Any], *, profile: str = VGG_PROFILE) -> str:
    """Domain-separated 248-bit digest of the server's entire frozen record.

    Thirty-one bytes fit canonically in the 254-bit circuit field without
    modular reduction or the reduced collision strength of a 128-bit digest.
    """
    message = json.dumps(public_context, sort_keys=True, separators=(",", ":"))
    return str(int.from_bytes(hashlib.sha256(
        (profile + "|" + message).encode("utf-8")
    ).digest()[:31], "big"))


def _valid_expected(expected: object) -> bool:
    if not isinstance(expected, dict):
        return False
    queue = expected.get("queue")
    masks = expected.get("masks")
    return (
        isinstance(queue, list) and 1 <= len(queue) <= MAX_AUDIT_STEPS
        and all(isinstance(item, dict) for item in queue)
        and isinstance(masks, (list, tuple)) and len(masks) == len(LAYER_INDICES)
        and all(type(mask) is bool for mask in masks) and any(masks)
        and isinstance(expected.get("context"), str)
    )


def _timing(response: dict[str, Any], name: str) -> float:
    """Use worker measurements only; older workers may omit optional timing."""
    value = response.get(name, 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProverUnavailable(f"Native prover returned invalid {name}")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ProverUnavailable(f"Native prover returned invalid {name}")
    return result


class CifarNovaBackend:
    """Persistent native Nova/IPA/Spartan worker for compact VGG11.

    The exact profile handshake completes before any commitment opening or
    private witness is sent. No simulator or alternative profile is accepted.
    """

    def __init__(self, executable: str | Path | None = None, *, profile: str = VGG_PROFILE,
                 learning_only: bool = False, learning_denominator: int = 1024, bounded_learning: bool = False) -> None:
        if profile not in (VGG_PROFILE, CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE, JOINT_PROFILE):
            raise ValueError("unsupported VGG11 circuit profile")
        self.profile = profile
        self.learning_only = learning_only
        suffix = ".exe" if os.name == "nt" else ""
        binary = "vgg11-joint-prover" if profile == JOINT_PROFILE else "vgg11-calibration-compact-prover" if profile == COMPACT_CALIBRATION_PROFILE else "vgg11-calibration-prover" if profile == CALIBRATION_PROFILE else "vgg11-prover"
        default = ROOT / "native" / "zkvfl-prover" / "target" / "release" / f"{binary}{suffix}"
        override = "ZKVFL_JOINT_PROVER" if profile == JOINT_PROFILE else "ZKVFL_COMPACT_CALIBRATION_PROVER" if profile == COMPACT_CALIBRATION_PROFILE else "ZKVFL_CALIBRATION_PROVER" if profile == CALIBRATION_PROFILE else "ZKVFL_CIFAR_PROVER"
        self.executable = Path(executable or os.environ.get(override, default)).resolve()
        self.last_verify_seconds = 0.0
        self._closed = False
        if not self.executable.is_file():
            raise ProverUnavailable(
                f"Native VGG11 Nova prover not found: {self.executable}. "
                "Build it with scripts/setup_zk_toolchain.ps1."
            )
        try:
            self.process = subprocess.Popen(
                [str(self.executable)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=None,
                text=True, encoding="utf-8", bufsize=1, cwd=str(ROOT),
            )
        except OSError as exc:
            raise ProverUnavailable("Could not start the native VGG11 Nova prover") from exc
        try:
            self.info = self._call({"op": "info"})
            if bool(self.info.get('bounded_learning',False)) != bounded_learning or (bounded_learning and not learning_only):
                raise ProverUnavailable('Bounded training requires an explicit learning-only numerical profile')
            if learning_only:
                if learning_denominator not in (1024, 8192) or self.info.get('proofs_disabled') is not True or self.info.get('learning_denominator') != learning_denominator:
                    raise ProverUnavailable(f'Expected the explicit learning-only worker with SGD step 1/{learning_denominator}')
            elif self.info.get('proofs_disabled') or self.info.get('learning_denominator', 128) != 128:
                raise ProverUnavailable('A learning-only worker cannot be used for the trusted proof protocol')
            if self.info.get("profile") != self.profile or "error" in self.info:
                raise ProverUnavailable(
                    f"Native prover profile {self.info.get('profile')!r} does not match {self.profile}. "
                    "Rebuild the vgg11-prover executable before sending private witnesses."
                )
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "CifarNovaBackend":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except (OSError, BrokenPipeError):
                pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        if self.process.stdout is not None:
            self.process.stdout.close()

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._closed or self.process.poll() is not None:
            raise ProverUnavailable("The native VGG11 Nova prover exited or is closed")
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except (OSError, BrokenPipeError, UnicodeError) as exc:
            raise ProverUnavailable("Communication with the VGG11 Nova prover failed") from exc
        if not line:
            raise ProverUnavailable("The native VGG11 Nova prover returned no response")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProverUnavailable("Invalid response from the native VGG11 Nova prover") from exc
        if not isinstance(response, dict):
            raise ProverUnavailable("Invalid response type from the native VGG11 Nova prover")
        if request.get("op") != "info" and "profile" in response and response["profile"] != self.profile:
            raise ProverUnavailable("Native worker changed the negotiated VGG11 circuit profile")
        return response

    def commit_batch(self, items: list[dict[str, Any]]) -> tuple[str, ...]:
        if not items:
            return ()
        response = self._call({"op": "commit_batch", "items": items})
        if "error" in response:
            raise ProofGenerationError("Native commitment generation failed: " + str(response["error"]))
        commitments = response.get("commitments")
        if not isinstance(commitments, list) or len(commitments) != len(items) or any(
            not isinstance(value, str) or not value.isdecimal() for value in commitments
        ):
            raise ProverUnavailable("Native prover returned an invalid commitment batch")
        return tuple(commitments)

    def prove(self, expected: dict[str, Any], witnesses: list[dict[str, Any]]) -> dict[str, Any]:
        if self.learning_only:
            raise ProofGenerationError('Proof generation is disabled in learning-only mode')
        if not _valid_expected(expected) or len(witnesses) != len(expected["queue"]):
            raise ValueError("a valid server statement and one witness per challenge are required")
        if expected.get("circuit_profile") != self.profile:
            raise ValueError("server statement does not select the trusted VGG11 circuit")
        response = self._call({"op": "prove", "expected": expected, "witnesses": witnesses})
        if "error" in response or not isinstance(response.get("proof"), str) or not response["proof"]:
            raise ProofGenerationError(str(response.get("error", "Witness rejected")))
        if type(response.get("steps")) is not int or response["steps"] != len(expected["queue"]):
            raise ProverUnavailable("Native proof has the wrong number of audited steps")
        for name in ("proof_bytes", "constraints"):
            if type(response.get(name)) is not int or response[name] <= 0:
                raise ProverUnavailable(f"Native prover returned invalid {name}")
        # Explicit allowlist. Never export private openings or an internal IVC object.
        return {
            "profile": self.profile, "proof": response["proof"],
            "steps": response["steps"], "proof_bytes": response["proof_bytes"],
            "constraints": response["constraints"],
            "setup_seconds": _timing(response, "setup_seconds"),
            "prove_seconds": _timing(response, "prove_seconds"),
        }

    def verify(self, expected: dict[str, Any], proof: dict[str, Any] | None) -> bool:
        if self.learning_only:
            return False
        self.last_verify_seconds = 0.0
        if not _valid_expected(expected) or not isinstance(proof, dict) or proof.get("profile") != self.profile:
            return False
        if expected.get("circuit_profile") != self.profile:
            return False
        if type(proof.get("steps")) is not int or proof["steps"] != len(expected["queue"]):
            return False
        if not isinstance(proof.get("proof"), str) or not proof["proof"]:
            return False
        # Ignore any statement embedded by an untrusted prover. The caller's
        # independent server record is the only expected statement sent.
        response = self._call({"op": "verify", "expected": expected, "proof": proof["proof"]})
        self.last_verify_seconds = _timing(response, "verify_seconds")
        return "error" not in response and response.get("valid") is True

    def check(self, expected: dict[str, Any], witnesses: list[dict[str, Any]]) -> dict[str, Any]:
        """Ask the native R1CS checker for diagnostics; this is not a ZK proof."""
        if not _valid_expected(expected) or len(witnesses) != len(expected["queue"]):
            raise ValueError("a valid server statement and one witness per challenge are required")
        response = self._call({"op": "check", "expected": expected, "witnesses": witnesses})
        if "error" in response:
            raise ProofGenerationError(str(response["error"]))
        return response
