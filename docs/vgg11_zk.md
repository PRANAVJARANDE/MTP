# Compact VGG11 with sampled federated training proofs

This experiment runs one federated zkVFL mode.

## Model and arithmetic

The separately negotiated profile is `cifar10-vgg11-compact-q65536-v1`:

- Native 32×32 RGB CIFAR-10 input; deterministic signed Q65536 scaling.
- Eight padded 3×3 convolutions, widths **1,2,2,2,4,4,4,4**.
- Five 2×2 max pools, after convolutions 1, 2, 4, 6, 8. Ties route gradients
  to the first maximum in row-major order.
- Three dense layers: **4→16→16→10**. Total **1,166 trainable parameters**.
- LeakyReLU slope 1/8, derivative zero at zero; final logits are linear.
- Half squared one-hot error; exact integer SGD, learning rate 1/128,
  coordinate gradient clipping to ±65536, ties rounded away from zero.
- Floor rescaling with a straight-through derivative. Signed intermediates
  must stay in `[-2^24,2^24)`; overflow aborts, never silently wraps.

This is a reduced-width, fixed-point VGG11 adaptation. It is not the standard
28.1-million-parameter implementation. Leaky activations, loss, initialization
and integer optimization are explicit adaptations. Small capacity limits accuracy.

## Federated and audit protocol

The 40-round config uses 4 clients, 4,000 training images, 200 training-holdout
images and 1,000 official test images. The 4,200-image training subset is split
before client partitioning. Dirichlet α=10 provides relatively balanced,
independent client partitions. It is a learning-oriented adaptation of the
paper's α=0.1 experiment. Each client visits its own examples once per round.
Every client starts from the current global parameters; the server aggregates
local parameters by sample-count-weighted integer FedAvg.
Two of the four clients are audited per round, with two sampled steps folded
per audit: 80 client proofs and 160 sampled steps over 40 successful rounds.

Client datasets and the complete sequence of parameter checkpoints are committed
before unpredictable server challenges. Salts and trace openings stay local.
Sampled steps are deterministically replayed from each client's initial model.

Client audit draw weights are uniform in round 1. Later:

```
a_i = ||delta_i - weighted_mean_delta|| / max_j(distance_j)
      + (1 - cosine(delta_i, weighted_mean_delta)) / 2
A_i = 0.7 * previous_A_i + 0.3 * a_i
p_i proportional to max(normalized_A_i, 1e-12) * pass_multiplier_i
pass_multiplier_i <- 0.6 * pass_multiplier_i after a valid audit
```

Clients are drawn without replacement using cryptographically unpredictable
randomness. The logged probabilities are **initial draw weights**, not marginal
inclusion probabilities.

Sample budget:

```
k = ceil(log(delta) / log(1 - f))
```

Defaults `f=0.5`, `delta=0.25` require two samples: a conditional miss bound of
25% if at least half the committed steps violate the layers actually checked.
This does not imply 75% detection of every malicious client: the client must
first be selected, and its incorrect layer must be audited. Impossible budgets
are rejected rather than silently capped at the circuit's eight-step limit.

Layer importance uses the actual accumulated clipped SGD gradients, including
weights and biases, rather than a proxy derived from parameter differences:

```
I_l = norm(sum_t clipped_gradient_t[l]) / sum_j norm(sum_t clipped_gradient_t[j])
```

Layers with `I_l > 0.15` are selected; the highest-importance layer is the fallback
when none passes. This prunes **verification work**, not the trained network.
Importance scores and the selection policy are logged; the score calculation
itself is not proven.

## What the proof certifies

The native `vgg11-prover` constrains the entire forward pass, max-pool routing,
and all backpropagation dependencies needed for the selected layer updates.
It checks the selected updates against the committed before/after model and
registered image/label. Convolution dots use direct constraints. Dense dots use
zkCNN Algorithm 1-inspired constrained sumcheck. There is no FFT/GKR/Hyrax
implementation here, and the zkCNN inference paper is not a training protocol.

Nova genuinely folds the sampled SGD relations **within each client audit**;
Spartan/IPA produces one compressed zero-knowledge proof. Separate client/round
audit proofs are retained. There is no claim that concatenating proof files is
recursion, or that a single proof certifies all 40 global rounds.

Packed Poseidon commitments encode ten bounded 25-bit offset integers in each
250-bit field element, with domain, length and identifier separation. Both host
and circuit enforce the allowed message bounds; unrestricted integers cannot
be used to create digit-carry ambiguity.

Unsampled steps, unselected layer updates, preprocessing provenance, aggregation,
sampling policy and evaluation metrics are outside the proof. This is a local
CPU FL prototype, not a deployed multi-machine protocol or an independently
security-audited cryptographic library.

## Accuracy and validation evidence

A training-only pilot on the selected 4,000/200 split improved holdout accuracy
from **8.5% to 18% in ten rounds**, with loss falling from 2.99961 to 0.43383.
Eight classes were predicted at its end. This is a learning check, not an official
test result or a completed 40-round proof experiment. Accuracy remains low.

The default uses ordinary FedAvg. Individual-round test accuracy may decrease.
`validation_backtracking=true` optionally tries server step fractions 1, 1/2,
1/4 and 1/8, accepting only non-decreasing holdout accuracy with lower loss,
otherwise retaining the previous global model. That setting needs its own
matching learning gate. It cannot guarantee increasing official test accuracy.
No test example is used to choose a step or initialize a model.

The genuine two-step all-layer proof benchmark produced a 13,168-byte proof:
894,210 primary Nova constraints, 381.57 s setup, 646.82 s proving, 6.63 s
verification, and about 2.42 GiB peak native working set in that session.
Setup is separate from proving in this measurement. CPU contention affects
these times. Pruned end-to-end timings are recorded separately; do not multiply
the smaller 350-parameter model's timings to estimate this model's run.

The real end-to-end `conv7` audit used 514,612 primary constraints and a
12,856-byte proof: 140.60 s setup, 209.81 s native proving and 2.35 s verification.
The full one-round validation, including registration and final diagnostics,
took 537.17 s. Its 12% accuracy on 100 official test images is a **one-round
smoke result**, not the final 40-round result.

For the selected two-client audit budget, measured timing projects approximately
**6.1 hours with key reuse to 9.1 hours if every proof needs fresh setup**.
A working estimate is about 7.6 hours; this is not an eight-hour cap. Different
layer masks and CPU load can move elapsed time outside that range.

## Run

Run the following commands from the repository root with the CIFAR-10 dataset
available under `data/`. Build the native prover and regenerate the proof
validation artifacts before starting a new run.

```powershell
. .\scripts\setup_zk_toolchain.ps1
$env:RAYON_NUM_THREADS = '4'
python check_vgg11_zk.py --prove
```

Reproduce the selected training-only pilot and independently re-evaluate its
saved parameters to prepare the matching learning gate:

```powershell
python scripts/probe_vgg11_learning.py --head-multiplier 10 --conv-multiplier 1.5 --train-samples 4200 --alpha 10 --rounds 10
python check_vgg11_learning.py
```

The 40-round runner requires both gates to pass. The [40-round configuration](../configs/vgg11_zk_40.json)
writes to `outputs/vgg11_zk/rounds_40_rerun`, which preserves the existing CSV.
For additional runs, use a copy of the configuration with a fresh `output_dir`.

```powershell
.\scripts\run_vgg11_cpu.ps1 -Config .\configs\vgg11_zk_40.json
```

The wrapper prevents idle sleep while the job runs. To run in the background
with stdout and stderr logs, use the background launcher. It writes
`latest.json` in the configured output directory's adjacent `_control`
directory.

```powershell
.\scripts\start_vgg11_background.ps1 -Config .\configs\vgg11_zk_40.json
```

Use `-Resume` with the same configuration when a new run has a saved
`checkpoint.json`. The retained 40-round CSV has no checkpoint to resume from.
The runner refuses duplicate jobs using `run.lock`. After a forced process
termination, inspect the PID before removing a stale lock.

Independently verify a saved proof against the trusted server request:

```powershell
python verify_vgg11_zk_proof.py --request outputs/vgg11_zk/validation/recursive.request.json --proof outputs/vgg11_zk/validation/recursive.proof.json
```

A fresh verifier process regenerates public parameters for its exact mask and
queue shape; that setup can take minutes. Verification timing alone excludes it.

To recalculate the runtime estimate from a new measurement, regenerate the
gates above and run the [one-round configuration](../configs/vgg11_zk_smoke.json).

```powershell
.\scripts\run_vgg11_cpu.ps1 -Config .\configs\vgg11_zk_smoke.json
python estimate_vgg11_cpu.py
```

## Outputs

The retained [40-round metrics CSV](../outputs/vgg11_zk/rounds_40/seed-7/zkvfl/metrics.csv)
contains the baseline and rounds 1–40.

A new run writes the following files under its configured `output_dir`.

- `manifest.json`: configuration, architecture, initializer, exact dataset
  archive indices and subset hash.
- `status.json` and `resources_latest.json`: phase and measured resource progress.
- `seed-7/zkvfl/checkpoint.json`: committed round progress and global parameters.
- `metrics.csv`: round accuracy/loss, timings, draw weights, importance scores,
  proof volumes and CPU/memory observations.
- `round-*.audit.json`, independent server requests and compressed proof files.
- Final train/validation/test classification metrics, class precision/recall/F1,
  confusion matrices and prediction counts.
- `completed.json`, `experiment_statistics.xlsx`, `report_verification.json`,
  worksheet previews and `report_completed.json` after a successful export.

The workbook contains one federated mode and measured statistics. Preview
rendering and formula-error checks run during export. Visually review every
worksheet before treating the workbook as the final reviewed report. A
one-round validation workbook is never the final 40-round workbook.

If export alone fails after training, all measurements remain on disk:

```powershell
python -c "from pathlib import Path; from src.experiments.cifar_reporting import export_excel; export_excel(Path('outputs/vgg11_zk/rounds_40_rerun'))"
```

Sources: [zkCNN paper](https://eprint.iacr.org/2021/673),
[authors' inference implementation](https://github.com/TAMUCrypto/zkCNN),
[Nova](https://github.com/microsoft/Nova),
[CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html).
