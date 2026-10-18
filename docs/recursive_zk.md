# Genuine recursive ZK training audits

## Run

```powershell
.\scripts\setup_zk_toolchain.ps1
python run_zkvfl.py --config configs/zkvfl_nova.json
```

The native executable is `native/zkvfl-prover/target/release/zkvfl-prover.exe`.
Set `ZKVFL_PROVER` or pass `--prover` to use a different build. NumPy is the only
Python runtime dependency. Rust dependencies are pinned by `Cargo.lock`, including
`nova-snark` 0.76.0; Rust 1.88 or later is required. The setup script installs
Rust and dependencies from their official distribution services inside `.tools/`.

## Training relation: tiny-cnn-q256-v2

The implementation proves a defined integer algorithm, not IEEE float64 NumPy
execution. Images are clipped to [-1,1] and quantized with ties-to-even rounding
at scale 256 before registration. Quantization and the origin of the data are
outside the proven relation. Training has:

- 16 private integer pixels and a private binary label;
- one valid 3x3 convolution with bias, yielding four activations;
- ReLU and a class-major 2x4 dense matrix with two biases;
- squared-error loss against the scale-256 one-hot target;
- explicit straight-through fixed-point backward arithmetic;
- per-sample SGD, using `parameter - nearest_away_from_zero(gradient/16)`.

Forward and backward rescalings by 256 use mathematical floor division,
including negative values. SGD instead uses exact integer nearest rounding,
with half ties away from zero: `sign(g) * ((abs(g) + 8) // 16)`. In particular,
equal small positive and negative gradients both produce zero updates.
The Rust circuit constrains a signed gradient's nonnegative bit `b`, forms
`g + 7 + b`, and applies floor division by 16 to obtain exactly that rounded
update. A prover cannot choose the rounding direction. Each quotient and
ordinary scalar is constrained to [-2^20, 2^20). Remainders are constrained to
[0,256), or [0,16) for the adjusted SGD division.
ReLU's derivative is zero at zero. Products, sums, label encoding and selected
parameter transitions are constrained in the field; quotient/range constraints
prevent accepting modular arithmetic in place of the specified small integers.

The wire parameter order is convolution weights (9), convolution bias (1),
dense weights class-major (8), and dense biases (2). All layers train normally.
FedAvg retains its specified integer floor rounding; only SGD update rounding
changed in v2.

For each challenged step the circuit checks:

1. Private input and label open the registered data commitment for the
   server-selected sample ID.
2. Private before/after weights open the precommitted checkpoints at the
   server-selected step and the following step.
3. The entire CNN forward pass is consistent with those before weights and data.
4. The backward and SGD updates of every selected logical layer are correct.

Selecting only `fc` removes convolution backward/update checks. Selecting only
`conv` removes dense-gradient/update checks, while retaining the forward pass
and dense weights needed to propagate errors to the convolution. Native tests
check that either selection has fewer constraints than checking both layers.
Unselected layer transitions are deliberately outside the proved relation.

## Commit before the server challenge

Every client registers salted Poseidon commitments to its integer samples and
labels before training. Domain tags, sample IDs, vector lengths and fresh
128-bit random salts are included. For every round the client submits its model
update, public sample schedule and commitments to all training checkpoints
**before** the server draws the audit. Interior checkpoints have independent
private random salts. Initial/final checkpoints use salt zero because their
model values are already public.

The server checks the checkpoint count, assigned schedule and that boundary
commitments open to its global model and the submitted final model. It then
selects clients, layers and samples using OS-backed unpredictable randomness.
For repeated epochs it chooses a random occurrence of each selected sample.
Training schedules remain seeded and reproducible. Audit challenges deliberately
cannot be reproduced from the public experiment seed.

The public statement contains a context digest, a logical-layer mask and an
ordered queue of `(sample_id, step_index, data_commit, before_commit, after_commit)`.
The context binds a fresh nonce, client, round, model endpoints, the registered
data/trace commitments, schedule and layer selection. Each recursive step must
consume exactly the next public queue entry; it cannot choose a substitute
sample, checkpoint or order. Verification requires the expected step count and
an empty queue after the folds.

The server records this statement independently in `.request.json`. The prover
returns only the compressed proof and nonprivate measurements. Verification
uses the retained server statement rather than a statement supplied by the proof.
A request file supplied by an attacker is not an independently trusted request.

Results are stored under `output_dir/tiny-cnn-q256-v2/`, including the mode CSVs
and a subdirectory per mode for requests, proofs and audits. Earlier profile
outputs are left untouched. The Python worker boundary checks the native
`info` profile on startup, before sending data or witnesses; a stale executable
must be rebuilt. Old v1 proof artifacts do not prove the v2 arithmetic relation
and are rejected explicitly. Regenerate proofs with the current backend.

This small prototype transfers complete commitment vectors; it does not claim
that this public metadata is constant-sized. Salts and checkpoint values remain
in client memory. The FL simulation runs on one machine; it is not a network
deployment or an enclave protecting a client from the local process owner.

## Real recursion and zero knowledge

The native circuit uses Microsoft's Nova library over the Pallas/Vesta curve
cycle, with Pedersen vector commitments, IPA polynomial evaluation arguments and
Spartan compression. `RecursiveSNARK::prove_step` folds the sampled computations
sequentially. `CompressedSNARK::prove` supplies the randomized zero-knowledge
proof; the internal recursive IVC object is never serialized to the server.
There is no fabricated timing/size estimate or simulated acceptance fallback.

Public parameters and compressed proving/verifying keys are generated from the
trusted circuit profile and cached by `(request count, selected layers)` in the
worker. The verifier chooses this profile from its expected request; a prover
cannot supply a replacement circuit or verification key. No KZG trusted setup
is used by this Pedersen/IPA configuration.

The screenshots describe an abstract binary Fold/Prove/Verify construction.
This implementation is a **Nova-based adaptation**, using sequential folding
rather than a balanced tree of independently completed SNARK proofs. Salted
Poseidon data/checkpoint commitments authenticate the samples and trace;
polynomial commitments operate inside Nova/Spartan.

Primary framework reference: [Microsoft Nova](https://github.com/microsoft/Nova).
The arithmetic relation, protocol binding and Python/native interoperability in
this repository are custom code and have not received an independent security audit.

## Layer and client selection

Importance is computed by the server per logical layer (weights and bias
together), normalizing its L2 norm by the sum of layer norms, then applying the
strict rule `importance > layer_threshold`. An explicit highest-layer fallback
avoids vacuous empty proofs. The first round selects a random nonempty layer set.

In this fixed-point SGD profile the server uses the cumulative **applied**
quantized gradient `16 * (global_parameters - submitted_parameters)`. This is the
sum of gradients actually applied after rounding to the optimizer's precision.
It is derivable from already public models and avoids trusting a client-reported
gradient summary. It is an adaptation of the paper's raw-gradient importance;
the normalization formula and strict threshold are unchanged.

Client selection is uniform in the first round, then weighted by anomaly score
times a persistent success multiplier. A successful proof multiplies the next
round's weight by `pass_probability_decay`. Failed clients are forced into future
verification until they pass, even if this exceeds the normal sampling budget.
Recorded weights are initial draw probabilities, not marginal inclusion
probabilities for sampling without replacement.

Only failed checked clients are excluded. Unchecked clients still participate,
as in the sampled workflow. If every client fails, the previous global model is
retained; a rejected update is never reintroduced to ensure an aggregate exists.

## Scope and adversarial tests

The proof establishes correctness of selected computations at authenticated
positions in a precommitted trace. It does **not** establish every unsampled
step, every omitted layer, full continuity correctness outside the sampled
transitions, exclusive data ownership, or that computation happened before a
particular physical time. Random audit selection is essential to its intended
statistical use. This is not a claim of full-training soundness from a partial
audit. Exact reproduction of the paper requires its concrete circuit, backend
and numerical specifications beyond the supplied screenshots.

The fake clients in the new runner know their samples and submit a coherent
checkpoint sequence containing fabricated transitions. Their rejection comes
from the actual arithmetic constraints, rather than a deliberately missing
witness. A sampled transition that happens to be correct can pass; checking
selected operations is the protocol's deliberate scope.

```powershell
python -m unittest discover -s tests -v
.\scripts\test_zkp.ps1
```

Fast Python tests cover exact model arithmetic, signed ties and rounding symmetry,
an eight-round training-quality regression, prover profile mismatches, registration,
boundary/model/schedule substitutions, immutable records, random sampling and
probability recalibration. Native R1CS tests cover honest witnesses, forged
updates with matching forged commitments, incorrect data/checkpoint openings,
field wraparound, ReLU zero, selected-layer scope and pruning costs. Opt-in
Python integration tests generate a real two-step recursive compressed proof
and check challenge/commitment/order corruption, wrong profiles, malformed proof
bytes and private opening substitution. Proof-generation and verification times
in CSVs are measured wall times and include setup on a worker's first use of a
circuit shape. `proof_size_bytes` counts the serialized compressed SNARK bytes,
excluding Base64/JSON and separately stored public request metadata.
