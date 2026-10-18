"""Historical hash-tree simulator, not recursive ZK or proof of training.

Unused by the default runner. See src.proofs.nova for the genuine backend.
"""

import hashlib
from dataclasses import dataclass

from src.proofs.zkp import SchnorrProof, scalar_from_digest, prove_knowledge, verify_knowledge


@dataclass(frozen=True)
class ProofLeaf:
    layer_name: str
    sample_id: int
    trace_digest: str
    zkp: SchnorrProof


@dataclass(frozen=True)
class ReMPoTProof:
    client_id: int
    round_index: int
    selected_layers: list[str]
    selected_samples: list[int]
    leaves: list[ProofLeaf]
    root_hash: str
    proof_size_bytes: int


def generate_rempot_proof(
    client_id: int,
    round_index: int,
    selected_layers: list[str],
    selected_samples: list[int],
    training_witness: dict[tuple[str, int], str],
) -> ReMPoTProof:
    leaves: list[ProofLeaf] = []
    for layer_name in selected_layers:
        for sample_id in selected_samples:
            key = (layer_name, sample_id)
            if key not in training_witness:
                raise ValueError(f"missing witness for layer={layer_name}, sample={sample_id}")
            trace_digest = training_witness[key]
            statement = _statement(client_id, round_index, layer_name, sample_id, trace_digest)
            witness_x = scalar_from_digest(trace_digest)
            nonce_material = f"{trace_digest}|{statement}|nonce"
            zkp = prove_knowledge(witness_x, statement, nonce_material)
            leaves.append(
                ProofLeaf(
                    layer_name=layer_name,
                    sample_id=sample_id,
                    trace_digest=trace_digest,
                    zkp=zkp,
                )
            )

    leaf_hashes = [_leaf_hash(leaf) for leaf in leaves]
    root_hash = _recursive_root(leaf_hashes)
    proof_size = sum(len(_leaf_hash(leaf)) for leaf in leaves) + len(root_hash)

    return ReMPoTProof(
        client_id=client_id,
        round_index=round_index,
        selected_layers=selected_layers,
        selected_samples=selected_samples,
        leaves=leaves,
        root_hash=root_hash,
        proof_size_bytes=proof_size,
    )


def verify_rempot_proof(proof: ReMPoTProof) -> bool:
    expected_count = len(proof.selected_layers) * len(proof.selected_samples)
    if len(proof.leaves) != expected_count:
        return False

    leaf_hashes = []
    for leaf in proof.leaves:
        statement = _statement(
            proof.client_id,
            proof.round_index,
            leaf.layer_name,
            leaf.sample_id,
            leaf.trace_digest,
        )
        if leaf.zkp.statement != statement:
            return False
        if not verify_knowledge(leaf.zkp):
            return False
        leaf_hashes.append(_leaf_hash(leaf))

    return _recursive_root(leaf_hashes) == proof.root_hash


def _statement(
    client_id: int,
    round_index: int,
    layer_name: str,
    sample_id: int,
    trace_digest: str,
) -> str:
    return f"client={client_id}|round={round_index}|layer={layer_name}|sample={sample_id}|trace={trace_digest}"


def _leaf_hash(leaf: ProofLeaf) -> str:
    material = (
        f"{leaf.layer_name}|{leaf.sample_id}|{leaf.trace_digest}|"
        f"{leaf.zkp.public_y}|{leaf.zkp.commitment_a}|{leaf.zkp.response_z}"
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _recursive_root(hashes: list[str]) -> str:
    if not hashes:
        return hashlib.sha256(b"empty-rempot-proof").hexdigest()
    level = hashes
    while len(level) > 1:
        next_level = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            next_level.append(hashlib.sha256(f"{left}|{right}".encode("utf-8")).hexdigest())
        level = next_level
    return level[0]
