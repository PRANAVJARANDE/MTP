# Native sampled-training ZKP backend

The executable is a persistent JSON-lines worker. It accepts one request per
stdin line and writes one JSON response per stdout line. Diagnostic messages
go to stderr. The Python integration is `src/proofs/nova.py`.

The pinned dependency is Microsoft `nova-snark` 0.76.0. The backend uses
Pallas/Vesta, transparent IPA polynomial commitments, recursive Nova folding,
and Spartan compression. Only `CompressedSNARK` is serialized. The uncompressed
IVC state contains private information and is never exported.

The circuit profile `tiny-cnn-q256-v2` is a 4x4 grayscale image, one 3x3
convolution filter, ReLU, and a two-output dense layer. Arithmetic has scale
256; the loss derivative is squared-error, and SGD uses a learning-rate
denominator of 16. SGD rounds the signed gradient divided by 16 to nearest,
with ties away from zero: `sign(g) * ((abs(g) + 8) // 16)`. Its constrained
implementation is `floor((g + 7 + nonnegative_bit(g)) / 16)`, using the sign
bit from the gradient's signed range decomposition. Small negative gradients
therefore do not accumulate the upward drift caused by floor SGD rounding.
Signed values are bounded to `[-2^20, 2^20)`. Forward and backward rescaling
by 256 continues to use mathematical floor with constrained nonnegative
remainders. See the matching integer implementation in
`src/models/fixedpoint_cnn.py`. Version 1 proofs use a different training
relation and must be regenerated for this profile.

Every recursive step proves the complete forward calculation and the selected
layer's backward/SGD transition. Selecting only one layer actually removes the
other layer's backward/update constraints from the circuit. Both layer masks,
the context, and the ordered server challenge are public inputs. The circuit
consumes one challenge entry at a time; verification checks that every entry was
consumed. Each entry opens registered data and before/after checkpoints using
salted Poseidon commitments. A challenge about sampled steps establishes those
steps and selected layers; it does not establish omitted training steps.

Dataset/checkpoint commitments are Poseidon hash commitments. Polynomial
commitments are used internally by the SNARK. This is a concrete adaptation of
the supplied ReMPoT workflow, not an implementation of an unspecified pairwise
polynomial-commitment folding protocol.

## Build and check

On Windows, run from the repository root:

```powershell
.\scripts\setup_zk_toolchain.ps1
```

The script downloads Rust into `.tools/`, uses the Rust distribution's bundled
GNU linker, and does not change global PATH or an existing Rust installation.
Other platforms with Rust 1.88 or later can run:

```text
cargo build --release --locked --manifest-path native/zkvfl-prover/Cargo.toml
cargo test --release --locked --manifest-path native/zkvfl-prover/Cargo.toml
cargo test --release --locked --manifest-path native/zkvfl-prover/Cargo.toml -- --include-ignored
```

The final command includes real two-sample recursive proving, compression,
verification, and public-statement tampering checks. The ordinary tests check
the arithmetic R1CS directly, including forged selected updates with matching
forged commitments, rejection of old floor SGD traces, signed nearest rounding
and ties, wrong data openings, ReLU at zero,
range overflow, and the intended scope of omitted layer updates.

## Worker operations

* `{"op":"info"}` returns the circuit and cryptographic profile.
* `commit_batch` accepts `items` with `domain` (`data` or `checkpoint`), a
  canonical decimal field `salt`, and signed integer `values`. Data values are
  `[sample_id, pixel_0, ..., pixel_15, label]`. Checkpoint values are
  `[checkpoint_index, parameter_0, ..., parameter_19]`. Returned `commitments`
  are canonical decimal field elements. Domain and length are included in
  every Poseidon preimage.
* `prove` accepts `expected` and private `witnesses`. Each witness contains
  `trace`, `data_salt`, `before_salt`, and `after_salt`. Trace fields consumed
  by the circuit are `sample_id`, `step_index`, `input`, `label`,
  `before_params`, and `after_params`; arithmetic is recomputed and constrained.
  The result contains the base64 compressed `proof`, `steps`, `proof_bytes`,
  `constraints`, `setup_seconds`, and `prove_seconds`.
* `verify` accepts the verifier's own `expected` record and base64 `proof`,
  returning `valid` plus timing metadata. It does not read an expected
  statement or a verification key from the proof.

An `expected` record is `{context, masks, queue}`. `context` is a canonical
decimal field element, `masks` is `[prove_convolution, prove_dense]`, and each
queue entry contains `sample_id`, `step_index`, `data_commit`, `before_commit`,
and `after_commit`. Queues contain 1 to 64 distinct training-step requests.
Public parameters and compression keys are generated locally and cached in
memory per queue length and mask; no trusted setup files or witness files are
created. The server must retain the commitment vectors before selecting a
challenge and validate public global/final boundary commitments; the Python
training protocol performs these checks.
