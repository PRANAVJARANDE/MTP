"""Historical, insecure proof-flow simulator; unused by the default runner.

The witness scalar and nonce are derived from public data. This code provides
neither a private witness nor evidence of training. Do not use it for security
claims. The real backend is src.proofs.nova and native/zkvfl-prover.
"""

import hashlib
from dataclasses import dataclass


P = 2**127 - 1
Q = P - 1
G = 3


@dataclass(frozen=True)
class SchnorrProof:
    public_y: int
    commitment_a: int
    response_z: int
    statement: str


def scalar_from_digest(digest: str) -> int:
    return int(hashlib.sha256(digest.encode("utf-8")).hexdigest(), 16) % Q


def prove_knowledge(witness_x: int, statement: str, nonce_material: str) -> SchnorrProof:
    public_y = pow(G, witness_x, P)
    nonce = int(hashlib.sha256(nonce_material.encode("utf-8")).hexdigest(), 16) % Q
    commitment_a = pow(G, nonce, P)
    challenge = _challenge(public_y, commitment_a, statement)
    response_z = (nonce + challenge * witness_x) % Q
    return SchnorrProof(
        public_y=public_y,
        commitment_a=commitment_a,
        response_z=response_z,
        statement=statement,
    )


def verify_knowledge(proof: SchnorrProof) -> bool:
    challenge = _challenge(proof.public_y, proof.commitment_a, proof.statement)
    left = pow(G, proof.response_z, P)
    right = (proof.commitment_a * pow(proof.public_y, challenge, P)) % P
    return left == right


def _challenge(public_y: int, commitment_a: int, statement: str) -> int:
    material = f"{public_y}|{commitment_a}|{statement}"
    return int(hashlib.sha256(material.encode("utf-8")).hexdigest(), 16) % Q
