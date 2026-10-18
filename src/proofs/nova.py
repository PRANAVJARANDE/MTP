"""Python boundary for the real Nova/IPA/Spartan proving executable.

Only compressed proofs cross the verifier boundary. Private witnesses are sent
to the local prover over stdin, never written into the proof artifact. The
verifier always supplies its own previously recorded public statement.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROFILE = "tiny-cnn-q256-v2"


class ProverUnavailable(RuntimeError):
    """The genuine proving backend cannot run; there is no simulated fallback."""


class ProofGenerationError(RuntimeError):
    """The native prover rejected a witness or failed to produce a proof."""


def context_scalar(public_context: dict[str, Any]) -> str:
    """128-bit domain-separated digest, representable in the circuit field."""
    message = json.dumps(public_context, sort_keys=True, separators=(",", ":"))
    return str(int.from_bytes(hashlib.sha256(
        (PROFILE + "|" + message).encode("utf-8")
    ).digest()[:16], "big"))


class NovaBackend:
    """One persistent native worker, reusing public parameters/proving keys.

    The Rust worker chooses circuit shape from the verifier-supplied layer mask
    and request count. It does not trust a circuit/key embedded in a proof.
    """

    def __init__(self, executable: str | Path | None = None) -> None:
        suffix = ".exe" if os.name == "nt" else ""
        default = ROOT / "native" / "zkvfl-prover" / "target" / "release" / (
            "zkvfl-prover" + suffix
        )
        self.executable = Path(executable or os.environ.get("ZKVFL_PROVER", default)).resolve()
        if not self.executable.is_file():
            raise ProverUnavailable(
                f"Native Nova prover not found: {self.executable}. "
                "Run scripts/setup_zk_toolchain.ps1 and build the Rust backend "
                "as documented in docs/recursive_zk.md."
            )
        try:
            self.process = subprocess.Popen(
                [str(self.executable)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=None,
                text=True, encoding="utf-8", bufsize=1,
                cwd=str(ROOT),
            )
        except OSError as exc:
            raise ProverUnavailable("Could not start the native Nova prover") from exc
        try:
            info = self._call({"op": "info"})
            if info.get("profile") != PROFILE:
                raise ProverUnavailable(
                    f"Native prover profile {info.get('profile')!r} does not match {PROFILE}. "
                    "Rebuild it with scripts/setup_zk_toolchain.ps1."
                )
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "NovaBackend":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)
        if self.process.stdout is not None:
            self.process.stdout.close()

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.process.poll() is not None:
            raise ProverUnavailable("The native Nova prover exited unexpectedly")
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except (OSError, BrokenPipeError) as exc:
            raise ProverUnavailable("Communication with the Nova prover failed") from exc
        if not line:
            raise ProverUnavailable("The native Nova prover returned no response")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProverUnavailable("Invalid response from the native Nova prover") from exc
        if not isinstance(response, dict):
            raise ProverUnavailable("Invalid response type from the native Nova prover")
        return response

    def commit_batch(self, items: list[dict[str, Any]]) -> tuple[str, ...]:
        response = self._call({"op": "commit_batch", "items": items})
        if "error" in response:
            raise ProofGenerationError("Native commitment generation failed: " + str(response["error"]))
        commitments = response.get("commitments")
        if not isinstance(commitments, list) or len(commitments) != len(items):
            raise ProverUnavailable("Native prover returned an invalid commitment batch")
        return tuple(str(value) for value in commitments)

    def prove(self, expected: dict[str, Any], witnesses: list[dict[str, Any]]) -> dict[str, Any]:
        response = self._call({"op": "prove", "expected": expected, "witnesses": witnesses})
        if "error" in response or not response.get("proof"):
            raise ProofGenerationError(str(response.get("error", "Witness rejected")))
        # Explicit allowlist: no witness or raw internal IVC object is exported.
        return {
            "profile": PROFILE,
            "proof": response["proof"],
            "steps": int(response.get("steps", len(expected["queue"]))),
            "proof_bytes": int(response.get("proof_bytes", 0)),
            "constraints": int(response.get("constraints", 0)),
        }

    def verify(self, expected: dict[str, Any], proof: dict[str, Any] | None) -> bool:
        if not isinstance(proof, dict) or proof.get("profile") != PROFILE:
            return False
        if proof.get("steps") != len(expected["queue"]) or not isinstance(proof.get("proof"), str):
            return False
        response = self._call({"op": "verify", "expected": expected, "proof": proof["proof"]})
        return response.get("valid") is True
