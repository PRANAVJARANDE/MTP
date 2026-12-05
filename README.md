# zkVFL with compact VGG11

This CPU experiment trains a reduced-width, fixed-point VGG11 on CIFAR-10.
Clients train locally and the server aggregates their updates. Nova folds
sampled SGD steps within each client audit, and Spartan/IPA compresses the
result into a zero-knowledge proof.

The [retained metrics CSV](outputs/vgg11_zk/rounds_40/seed-7/zkvfl/metrics.csv)
contains the baseline and all 40 rounds of the completed experiment.

## Setup on Windows

Run from the repository root.

```powershell
python -m pip install numpy psutil
.\scripts\setup_zk_toolchain.ps1
```

The setup script uses a workspace-local Rust toolchain to build `vgg11-prover`.
If the CIFAR-10 archive and cache are both missing from `data/`, fetch the
dataset with the existing loader.

```powershell
python -c "from src.data.cifar import load_cifar; load_cifar('cifar10', 'data', train_samples=10, test_samples=10)"
```

## Reproduce the experiment

Regenerate the proof and learning checks before starting a new run. The
[experiment guide](docs/vgg11_zk.md#run) gives the commands for each check, a
one-round run, the full 40-round run, and independent proof verification.
The default 40-round configuration writes new results to
`outputs/vgg11_zk/rounds_40_rerun`.

## Run the Python tests

```powershell
python -m unittest discover -s tests -v
```

## Paired non-IID calibration experiment

`run_non_iid_comparison.py --config configs/non_iid_comparison.json` runs eight
clients for 100 rounds per condition on the full CIFAR-10 split. Both conditions
start from the same saved model and use identical client partitions and image
schedules. Every client with an EMA anomaly score at least 1.0 submits proofs.
Set `threshold_direction` to `below` for the opposite inclusive rule.
The configured restart reads the preserved initial weights through
`initial_model_path` and writes the threshold-1.0 run to its own output folder.

The calibrated condition adds class-prototype-guided synthetic classifier
updates using the existing integer squared loss. It is a calibration-only
adaptation of RoFLCCA. Separate Nova proofs cover sampled calibration updates.
The baseline also uses the requested threshold selection policy.

Set `CODEX_PRIMARY_RUNTIME` to the bundled dependencies directory for Excel
export. `scripts/start_non_iid_comparison.ps1 -RuntimeDirectory <directory>`
starts a hidden worker with persistent logs. Pass `--resume` to the Python
entry point, or `-Resume` to the launcher, to continue saved round boundaries.
The output folder contains the paired checkpoints, raw CSVs, real proofs and
`non_iid_comparison.xlsx`. The workbook refreshes every five rounds.

### Per-round accuracy with visible console logs

Run this in PowerShell from the repository root:

```powershell
.\scripts\run_non_iid_comparison.ps1
```

This foreground launcher uses `configs/non_iid_per_round.json`. All eight
clients are honest. Both conditions use the same saved initial weights and
partitions, 45,000 training images, 5,000 validation images, 10,000 test images,
100 rounds and threshold 1.0. Validation accuracy and loss are measured after
**every round**, including round zero. Test accuracy is retained at round zero
and the final round; validation is the per-round learning curve.

The new folder is `outputs/non_iid_comparison/seed7_8clients_100rounds_per_round`.
It preserves the older partially completed experiment. Missing historical
validation measurements from that experiment are not interpolated or backfilled.
Each condition's `rounds.csv` and checkpoint are saved every round; the Excel
`Rounds` tab includes those measurements and refreshes every five rounds and
on completion. The terminal shows training, client scores, proof progress,
verification results, validation accuracy/loss and round duration. The same
output is saved to a timestamped `.console.log`.

Press Ctrl+C once to stop. Use the same command with `-Resume` to continue
the saved rounds. An unfinished round is replayed. A hard shutdown may leave
`run.lock`; inspect its PID and checkpoints before removing that stale lock.
Keep the terminal open during computation. Idle sleep is inhibited while a
comparison is running, but shutdown or an explicit sleep still interrupts it.
Use `-RuntimeDirectory <bundled-dependencies-directory>` if runtime discovery
is unavailable. The older `start_non_iid_comparison.ps1` remains the hidden
background launcher; the new `run_` launcher keeps logs visible.

### Five seeds and two non-IID settings

```powershell
.\scripts\run_non_iid_comparison.ps1 -Study -ListRuns
.\scripts\run_non_iid_comparison.ps1 -Study
```

The study plan in `configs/non_iid_study.json` runs seeds 7, 17, 27, 37 and 47
at Dirichlet alpha 0.1 and 1.0. These are stronger and milder label-skew
settings; inspect actual client class counts and entropy in each partition.
Ten independent paired comparisons (20 training runs) execute sequentially
to avoid competing for CPU and memory. Within each pair, initialization,
partitions and training schedules match. Each seed generates its own initial
model. All clients remain honest, accuracy is evaluated every round, and real
sampled-step proofs are retained. Each pair writes its own measured Excel
workbook and raw per-round CSVs under
`outputs/non_iid_study/honest_5seeds_100rounds`; the runner does not currently
create a combined cross-seed workbook. Add `-Resume` to continue this study.
Do not change a saved configuration or study plan in place; use a new output
directory for changed settings.

### Twelve-hour pilot

```powershell
.\scripts\run_non_iid_comparison.ps1 -Study -Config configs/non_iid_12h_study.json -MaxHours 12
```

This separate pilot runs one seed at both alpha 0.1 and 1.0, with both
approaches and ten rounds per approach (four training runs). It retains the
full dataset, all eight honest clients, threshold 1.0 and real proofs.
Validation and Excel refresh every round. It writes to
`outputs/non_iid_study/honest_12h_pilot`; the five-seed study is unchanged.
The foreground supervisor stops the whole experiment/prover process tree
one minute before twelve hours if the pilot has not finished. Completed
rounds remain valid; an unfinished round must be replayed. A forced cutoff
can leave a stale `run.lock` and an Excel refresh may lag behind checkpoints.
Inspect the saved PID and checkpoints before removing a stale lock. See
`budget_status.json` for the actual termination state; an old child status
may still say running after a forced stop. `-Resume` starts a new invocation
with a new time allowance; it does not reuse the previous deadline.

Ten rounds and one seed provide preliminary evidence only, not a converged
model or an estimate of variation across seeds. The time limit bounds
computation, not the number of completed rounds; do not report the pilot as
complete unless both conditions finish in both data settings.

### Combined-proof timing benchmark

`scripts/benchmark_joint_proof.py` tests three continuation rounds from the
saved strong-non-IID calibrated model. All eight clients train and calibrate
in every round. Client 5 is deliberately audited for timing, independently
of the threshold policy. Identical sampled witnesses are proved using the
original two-stage proofs and a single combined Nova/Spartan proof. Each
combined fold checks one image update and one calibration update; both
server-frozen commitment queues and contexts remain public. The combined
calibration circuit treats padded zeros as constants and aliases frozen
encoder output weights to their inputs, retaining the original commitments.
This changes proof execution, not training or calibration frequency.

The native binary is `vgg11-joint-prover`, with its own trusted profile.
Results under `outputs/joint_proof_benchmark/three_rounds` distinguish cold
setup, proving, generation wall time, verification and proof bytes. The
benchmark rejects recommitted changes to classifier and encoder weights,
changed calibration contexts and corrupted compressed proofs. These checks
do not prove the provenance of class statistics or every unselected training
step. This benchmark isolates proof costs; full threshold-selected runs are
required before claiming total baseline-versus-calibration runtime savings.

The `--mode compact` benchmark replays those same three model rounds and
generates the original and optimized calibration proofs back-to-back on the
same witnesses. It shares the image proof between the two alternatives and
alternates their proof order. Full model hashes and validation accuracy must
match the first benchmark after each round. The optimized standalone profile
is `cifar10-vgg11-calibration-compact-q65536-v1`; numeric training, commitments,
sample counts and calibration frequency are preserved. The paired results
are under `outputs/joint_proof_benchmark/compact_paired`. The incomplete
`compact_calibration` attempt was stopped before completing any trial to
replace it with this paired comparison and is excluded from the analysis.

`configs/non_iid_compact_proofs.json` opts a fresh ten-round main comparison
into the smaller calibration circuit. Existing configurations retain the
original proof profile. This is a proof-cost optimization, not periodic
calibration. The standalone verifier accepts an explicitly trusted compact
or joint profile via `--profile`.
