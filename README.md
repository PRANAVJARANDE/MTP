# zkVFL: recursive zero-knowledge CNN training audits

The default runner uses a **real Nova recursive proof with a compressed
Spartan/IPA zero-knowledge proof**, backed by a constrained fixed-point CNN.
It implements random client/sample challenges, pruning-based logical layer
selection, commitment openings, recursive accumulation and server verification.

The initial circuit profile is intentionally small: **4x4 grayscale images,
one 3x3 convolution, ReLU, two dense outputs, Q256 integers, squared-error loss
and per-sample SGD at learning rate 1/16**. This is a precisely specified
training algorithm, separate from the historical float64/softmax simulation.

## Build and run (Windows)

Python needs NumPy. The setup script installs Rust inside `.tools/`, downloads
locked dependencies and builds the native prover; it does not install a global
Rust toolchain or change the machine PATH.

```powershell
.\scripts\setup_zk_toolchain.ps1
python run_zkvfl.py
```

Edit [configs/zkvfl_nova.json](configs/zkvfl_nova.json). The default runs two
clients (one free rider), one round and two sampled steps per checked client.

```powershell
python run_zkvfl.py --rounds 2
python run_zkvfl.py --run-mode all
```

Outputs in `outputs/nova/` contain actual timings, compressed proof byte counts,
per-round audit reports, server `.request.json` files and `.proof.json` files.
Private samples, checkpoint openings and salts are **not** saved in artifacts.

Verify a saved proof against the independently retained server request:

```powershell
python verify_zk_proof.py --request outputs/nova/zkvfl/round-001-client-000.request.json --proof outputs/nova/zkvfl/round-001-client-000.proof.json
```

## Verification

```powershell
python -m unittest discover -s tests -v
.\scripts\test_zkp.ps1
```

The second command includes native constraint tests and real compressed proof,
commitment, challenge and corruption tests. Setup is cached per circuit shape
for the lifetime of each native worker.

See [docs/recursive_zk.md](docs/recursive_zk.md) for the exact proven relation,
paper adaptations and limitations. Proofs audit the challenged steps/layers
within a precommitted trace; omitted training operations remain outside the claim.
This is a research implementation and has not received a cryptographic audit.

## Earlier phases

`python run_phase2.py` still runs the original vanilla FL baseline. The old
`configs/zkvfl_config.json`, `src/experiments/zkvfl_runner.py` and
`src/proofs/{zkp,rempot}.py` are historical simulation code. Their public-digest
Schnorr equations and hash tree do not prove training and are not used by the
default runner. The real backend fails explicitly if its executable is missing.
