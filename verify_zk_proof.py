"""Verify a compressed proof against an independently retained server request."""

import argparse
import json
from pathlib import Path

from src.proofs.nova import PROFILE, NovaBackend, ProverUnavailable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True, help="Trusted server-generated .request.json")
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--prover", type=Path)
    args = parser.parse_args()
    expected = json.loads(args.request.read_text(encoding="utf-8"))
    proof = json.loads(args.proof.read_text(encoding="utf-8"))
    if proof.get("profile") != PROFILE:
        parser.error(f"Proof profile {proof.get('profile')!r} is incompatible with {PROFILE}; regenerate the proof with the current backend.")
    try:
        with NovaBackend(args.prover) as backend:
            valid = backend.verify(expected, proof)
    except ProverUnavailable as exc:
        parser.error(str(exc))
    print("ACCEPT" if valid else "REJECT")
    raise SystemExit(0 if valid else 1)


if __name__ == "__main__":
    main()
