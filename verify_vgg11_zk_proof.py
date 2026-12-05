"""Verify a compressed VGG11 ZK proof against an independent server record."""

import argparse
import json
from pathlib import Path

from src.models.vgg11_fixedpoint import PROFILE
from src.models.classifier_calibration import CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE
from src.proofs.cifar_nova import CifarNovaBackend, JOINT_PROFILE
from src.proofs.joint_nova import JointNovaBackend, joint_statement
from src.proofs.nova import ProverUnavailable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True, help="Independently retained trusted server .request.json")
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--prover", type=Path)
    parser.add_argument("--profile", choices=(PROFILE, CALIBRATION_PROFILE, COMPACT_CALIBRATION_PROFILE, JOINT_PROFILE), default=PROFILE,
                        help="Trusted training relation, selected independently of the proof artifact")
    args = parser.parse_args(argv)
    try:
        expected = json.loads(args.request.read_text(encoding="utf-8"))
        proof = json.loads(args.proof.read_text(encoding="utf-8"))
        if not isinstance(expected, dict) or not isinstance(proof, dict) or proof.get("profile") != args.profile:
            parser.error("proof does not match the independently retained server circuit profile")
        if args.profile == JOINT_PROFILE:
            joint_statement(expected.get("image"), expected.get("calibration"))
            with JointNovaBackend(args.prover) as backend:
                valid = backend.verify_joint(expected, proof)
        else:
            if expected.get("circuit_profile") != args.profile:
                parser.error("server record does not select the trusted circuit profile")
            with CifarNovaBackend(args.prover, profile=args.profile) as backend:
                valid = backend.verify(expected, proof)
    except (OSError, ValueError, ProverUnavailable) as error:
        parser.exit(2, str(error) + "\n")
    print("ACCEPT" if valid else "REJECT")
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
