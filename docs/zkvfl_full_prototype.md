# Earlier zkVFL simulation (superseded)

The default runner now uses genuine Nova recursive training proofs.
See [recursive_zk.md](recursive_zk.md) for build instructions, the constrained
CNN relation, sampled verification scope, proof artifacts and tests.
The text below describes the historical simulation in
`src/experiments/zkvfl_runner.py`; its public-digest Schnorr equations and hash
tree do not prove training and are not used by `python run_zkvfl.py`.

This implementation focuses on the major mechanisms of the base paper:

- CNN clients
- divided client datasets
- free-rider attacks
- anomaly scoring
- anomaly-aware verification sampling
- selected-layer proof requests
- ReMPoT-style recursive proof aggregation
- ZKP-style client proof generation and server verification
- final result comparison against no-attack and attacked FedAvg

## Run

```powershell
python run_zkvfl.py
```

## Important Practical Note

The proof backend is intentionally CPU-friendly. It uses Schnorr-style
non-interactive proof of knowledge over training-trace commitments, then combines
leaf proofs with a ReMPoT-style recursive hash tree.

This is not a full neural-network zkSNARK. It is a pluggable proof backend that
preserves the base paper's implementation flow:

```text
selected client -> generate proof -> recursive ReMPoT aggregation -> server verify -> accept/reject update
```

A heavier proof backend can later replace `src/proofs/zkp.py` and
`src/proofs/rempot.py` without changing the FL workflow.
