# Phase 1: Paper-To-System Mapping For zkVFL

This document maps the base paper into implementation modules. It is intentionally
architecture-only: no training code, proof code, or experiment runner belongs in
Phase 1.

## Source Scope

Primary base paper:

- `D:\Work\MTP\MTP Docs\Base Paper.pdf`
- Title: `zkVFL: Verifiable Federated Learning for Free-Rider Attacks via Efficient Zero-Knowledge Proofs`

Reference thesis direction:

- `D:\Work\MTP\Minor Presentations\2022-IMT-087.pdf`
- Theme: robust, efficient, and verifiable federated learning with zero-knowledge
  defense against free-rider clients.

Research direction note:

- `D:\Work\MTP\MTP Docs\MTP_PAPERS.pdf`
- It positions zkVFL as the base paper and lists later extensions such as
  bias-aware FL, reputation-based verifiable FL, digital twin/energy-aware
  verification, and RoFL-style update constraints.

## Implementation Objective

The base implementation should reproduce the workflow of zkVFL:

1. Train a federated model with multiple clients.
2. Simulate free-rider clients that submit fake model updates.
3. Score clients by update anomaly.
4. Select suspicious clients for verification.
5. Select important model layers and sample subsets for proof generation.
6. Generate and verify a proof of local training for selected clients.
7. Aggregate only accepted updates.
8. Produce accuracy and overhead results comparable in structure to the paper.

Because the current environment is CPU-only, the first runnable version should be
a faithful scaled prototype, not an immediate full reproduction of CIFAR-10/100
with AlexNet/VGG11 and full cryptographic training proofs.

## System Modules

### 1. Experiment Configuration

Purpose:

- Holds all experiment settings in one place.

Planned fields:

- dataset name
- model name
- number of clients
- number of FL rounds
- local epochs
- batch size
- IID or non-IID split mode
- attacker ratio
- attack type
- defense mode
- anomaly decay factor
- layer importance threshold
- verification sampling ratio
- proof backend type
- random seed

Why it matters:

- The paper compares many attack ratios, attack types, models, and datasets.
  A clear config layer prevents hard-coded experiments.

### 2. Data Partitioning

Purpose:

- Splits a central dataset into client-local datasets.

Required modes:

- IID split for debugging.
- Label-skew non-IID split for early realistic FL tests.
- Dirichlet non-IID split for paper-style experiments.

Paper relation:

- The paper uses non-IID data scenarios and acknowledges that client data
  heterogeneity affects update behavior.

Future extension:

- Bias-aware client recognition should use distribution metadata from this
  module to avoid treating honest heterogeneous clients as malicious.

### 3. Model Factory

Purpose:

- Creates the neural network used by all clients and the server.

CPU-first models:

- Logistic regression or small MLP for initial validation.
- Small CNN for MNIST/Fashion-MNIST.
- AlexNet-light for later CIFAR-10 experiments.

Paper-level models:

- AlexNet.
- VGG11.

Why staged:

- The paper reports proof times of tens to hundreds of seconds even under
  resource-aware settings. A CPU-only implementation should start small and
  scale only after the workflow is correct.

### 4. Federated Server

Purpose:

- Owns the global model and coordinates rounds.

Main responsibilities:

- initialize global model `theta_t`
- broadcast `theta_t` to clients
- receive client updates
- request proof generation from selected clients
- verify proofs
- aggregate accepted updates
- update anomaly and verification state
- evaluate global model

Paper equation:

```text
theta_{t+1} = sum_i (M_i / N) * theta_i^{t+1}
```

Implementation meaning:

- `M_i` is the number of samples owned by client `i`.
- `N` is the total number of samples over participating accepted clients.
- `theta_i^{t+1}` is the local model submitted by client `i`.

### 5. Federated Client

Purpose:

- Performs local training or, if malicious, returns a free-rider update.

Main responsibilities:

- receive global model
- train on private local data
- produce local model update
- expose per-layer gradient/update statistics
- generate proof when requested
- return update plus proof metadata

Client state:

```text
client_id
data_size
is_malicious
attack_type
local_dataset_profile
last_update
last_delta
anomaly_score
verification_required
verification_history
reputation_score
energy_score
```

Only the first group is needed for base zkVFL. Reputation and energy fields are
reserved for later thesis extensions.

### 6. Free-Rider Attack Module

Purpose:

- Generates fake updates for malicious clients.

Attack 1: simple attack

```text
theta_k^{t+1} = theta_t + epsilon
```

Meaning:

- The malicious client skips local training and returns the current global model
  plus random noise.

Attack 2: delta attack

```text
theta_k^{t+1} = theta_t - (theta_{t-1} - theta_t) + epsilon
```

Meaning:

- The malicious client imitates the recent global movement direction.

Attack 3: disguised attack

```text
theta_k^{t+1} = theta_t + phi_k(t) * epsilon_t
```

Meaning:

- The malicious client uses time-varying noise to look more like a genuine SGD
  update.

Expected behavior:

- Simple attacks should be easier to detect.
- Delta and disguised attacks should be harder.
- Higher attacker ratios should degrade plain FedAvg more severely.

### 7. Baseline Defense Module

Purpose:

- Provides comparison defenses before zkVFL is enabled.

Required baselines:

1. No defense:

```text
aggregate all submitted updates
```

2. Exclusion:

```text
if client is detected suspicious:
    remove client update from aggregation
```

3. Reduction:

```text
if client is detected suspicious:
    reduce client aggregation weight
```

Paper relation:

- The paper compares zkVFL with anomaly-based defenses that either exclude or
  reduce the influence of suspected free-riders.

### 8. Anomaly Scoring Module

Purpose:

- Computes suspicion scores from client model updates.

Core objects:

```text
client_delta_i = theta_i^{t+1} - theta_t
aggregate_delta = theta_{t+1} - theta_t
```

The paper's score combines:

- normalized Euclidean deviation
- cosine-direction mismatch
- historical behavior through exponential decay

Implementation shape:

```text
SDV_i,t = deviation(client_delta_i, aggregate_delta)
AScore_i = decayed_history(SDV_i,t)
```

Interpretation:

- Higher `AScore_i` means client `i` is more suspicious.
- Honest clients should usually remain low.
- Free-riders should accumulate higher anomaly scores over rounds.

Important implementation note:

- The anomaly score must be computed after updates are available, but before
  the next round's verification sampling policy is finalized.

### 9. Verification Sampling Module

Purpose:

- Selects which clients must provide proof.

Paper sampling idea:

```text
P_t(i) = AScore_i / sum_j AScore_j
```

Behavior:

- Higher anomaly score means higher verification probability.
- Passing verification reduces future verification probability.
- Failing verification forces future verification until the client passes.

Implementation responsibilities:

- normalize anomaly scores
- sample clients according to probability distribution
- maintain forced-verification list
- apply post-verification probability recalibration

CPU-first behavior:

- Start with a fixed verification budget per round, such as top-k suspicious
  clients or probability sampling over 5-10 clients.

### 10. Layer Importance Selector

Purpose:

- Reduces proof cost by selecting only important layers.

Paper formula:

```text
I_layer = ||G_layer||_2 / sum_k ||G_k||_2
```

Selection rule:

```text
if I_layer > delta:
    include layer in proof
```

Implementation meaning:

- `G_layer` can be derived from gradients or parameter deltas.
- `delta` controls proof cost.
- Higher `delta` means fewer layers are selected and proof generation is cheaper.

CPU-first fallback:

- Use top-k layer selection if thresholding selects no layers.

Expected output:

```text
selected_layers = [layer_name_1, layer_name_2, ...]
layer_importance = {layer_name: score}
```

### 11. Sample Selector

Purpose:

- Selects local data samples for proof generation.

Paper relation:

- zkVFL requests proofs for selected data samples and selected layers rather
  than requiring a proof over all local training.

Implementation shape:

```text
selected_sample_ids = sample(client_local_indices, proof_sample_count)
```

CPU-first behavior:

- Use a small number of samples per verified client.
- Log the count because proof cost depends on selected samples.

### 12. Proof Backend Interface

Purpose:

- Keeps zkVFL logic independent from the proof implementation.

Interface:

```text
generate_proof(client_state, selected_layers, selected_samples, public_inputs)
verify_proof(proof, public_inputs)
```

Recommended staged backends:

1. Proxy proof backend:
   - verifies training trace consistency
   - records simulated proof size and time
   - useful for validating full zkVFL workflow on CPU

2. Lightweight arithmetic proof backend:
   - proves a small operation or tiny model step
   - useful for demonstrating real proof mechanics

3. Full cryptographic backend:
   - optional later target
   - likely expensive for deep models on CPU

Why this abstraction matters:

- The paper's full ZKP cost is high. The FL and verification policy should be
  correct before attempting full cryptographic proof generation.

### 13. ReMPoT Proof Aggregator

Purpose:

- Combines multiple per-sample or per-layer proofs into one final proof.

Recursive structure:

```text
combine(proof_1, proof_2) -> proof_12
combine(proof_3, proof_4) -> proof_34
combine(proof_12, proof_34) -> final_proof
```

Implementation responsibilities:

- accept a list of proof objects
- combine them recursively
- expose final proof
- record proof generation time, verification time, and proof size

First implementation:

- Use an abstract proof tree with deterministic hashes or metadata.
- Later replace combine/verify internals with a real recursive proof scheme.

### 14. zkVFL Aggregation Policy

Purpose:

- Decides which updates are included in FedAvg.

Round behavior:

```text
for each client update:
    if client was selected for verification:
        include only if proof is valid
    else:
        include unless policy marks client blocked
```

Failed verification behavior:

```text
if proof invalid:
    exclude update
    mark client for forced verification in future rounds
```

Passed verification behavior:

```text
if proof valid:
    include update
    reduce future verification probability
```

Expected result:

- Free-riders should lose influence after failing verification.
- Honest clients should continue contributing.
- Global accuracy should stay closer to no-attack FedAvg than attacked FedAvg.

### 15. Metrics And Result Collector

Purpose:

- Records data needed to reproduce paper-style tables and plots.

Required metrics:

```text
round
test_accuracy
test_loss
attack_type
attacker_ratio
defense_mode
client_anomaly_scores
selected_clients_for_verification
selected_layers_per_client
selected_samples_per_client
proof_generation_time
proof_verification_time
proof_size
accepted_clients
rejected_clients
false_positive_count
false_negative_count
```

Paper-style outputs:

- accuracy curves over rounds
- final accuracy tables by attack type and attacker ratio
- proof overhead tables
- selected-layer/proof-cost analysis
- comparison against FedAvg and anomaly-only baselines

## Full Round Workflow

The planned zkVFL round should execute in this order:

```text
1. Server broadcasts global model theta_t.
2. Honest clients train locally.
3. Free-rider clients generate fake updates.
4. Clients submit updates.
5. Server estimates anomaly behavior from submitted updates.
6. Server selects clients for verification.
7. Server selects proof layers and samples for verified clients.
8. Selected clients generate proofs.
9. Server verifies proofs.
10. Server accepts or rejects updates.
11. Server aggregates accepted updates using FedAvg.
12. Server evaluates the new global model.
13. Server updates anomaly history and verification policy.
14. Metrics are written for plots and tables.
```

## Planned Project Structure

The later implementation can follow this structure:

```text
src/
  config/
    experiment_config.py
  data/
    partitions.py
  models/
    factory.py
  fl/
    client.py
    server.py
    aggregation.py
  attacks/
    free_rider.py
  defenses/
    baselines.py
    anomaly.py
    sampling.py
    layer_selection.py
  proofs/
    backend.py
    proxy_backend.py
    rempot.py
  experiments/
    runner.py
    metrics.py
  visualization/
    plots.py
```

No source files are created in Phase 1. This structure is the target for later
phases.

## CPU-Only Implementation Strategy

The first runnable implementation should use:

```text
dataset: MNIST or Fashion-MNIST
model: small CNN or MLP
clients: 5-10
rounds: 5-20
local epochs: 1
proof backend: proxy proof
```

Then scale to:

```text
dataset: CIFAR-10 subset
model: small CNN or AlexNet-light
clients: 10
rounds: 20-50
```

Paper-level experiments should be attempted only after the small pipeline is
correct:

```text
dataset: CIFAR-10 / CIFAR-100
model: AlexNet / VGG11
clients: 20
rounds: 100
```

## Phase 1 Acceptance Criteria

Phase 1 is complete when:

1. The base paper has been mapped into implementation modules.
2. Each module has clear responsibilities.
3. Each important equation has an implementation destination.
4. The per-round zkVFL workflow is explicit.
5. CPU-first constraints are accounted for.
6. Future thesis extensions have reserved state hooks.

## Next Phase

Phase 2 should implement only vanilla Federated Learning:

```text
server
clients
local training
FedAvg aggregation
accuracy/loss tracking
simple CPU-friendly dataset and model
```

No attacks, anomaly scoring, sampling, proofs, or ReMPoT should be added until
vanilla FL is working and producing stable accuracy curves.
