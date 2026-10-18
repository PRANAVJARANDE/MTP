# zkVFL Config Keywords

**The default real-ZK runner now reads `configs/zkvfl_nova.json`.**
The settings below describe the historical simulation config
`configs/zkvfl_config.json`. Its larger CNN is incompatible with the v1 circuit.

The real v1 profile fixes `image_size=4`, `conv_filters=1`, `num_classes=2`,
`batch_size=1` and `learning_rate=0.0625`. Other shapes require a matching new
training circuit and are rejected explicitly. `proof_sample_count` is capped at
8 (and the client's data size); samples are drawn randomly. Client checks use
random weighted sampling and failed clients remain forced. Audit randomness is
independent of the public training `seed`.

See [recursive_zk.md](../docs/recursive_zk.md) for the current parameters and
proof scope. Current outputs are in `outputs/nova/` by default.

Edit the main experiment config here:

```text
configs/zkvfl_config.json
```

## run_mode

Controls which scenario runs.

```json
"run_mode": "all"
```

Allowed values:

```text
all
zkp
no_attack
attacked_fedavg
```

Meaning:

```text
all
```

Runs all three independent scenarios:

```text
no_attack
attacked_fedavg
zkp / zkVFL
```

Output files:

```text
no_attack_metrics.csv
attacked_fedavg_metrics.csv
zkvfl_metrics.csv
```

```text
zkp
```

Runs only the defended zkVFL/ZKP scenario:

```text
anomaly scoring
top anomaly-aware sampling
proof generation
ReMPoT-style recursive proof aggregation
server proof verification
accepted/rejected clients
```

Output file:

```text
zkvfl_metrics.csv
```

```text
no_attack
```

Runs only clean FedAvg:

```text
all clients are honest
no free-rider attack
no proof verification
```

Output file:

```text
no_attack_metrics.csv
```

```text
attacked_fedavg
```

Runs only attacked FedAvg:

```text
malicious clients send fake updates
server accepts all clients
no proof verification
```

Output file:

```text
attacked_fedavg_metrics.csv
```

## Important Numerical Controls

```json
"num_clients": 10
```

Total clients in the FL simulation.

```json
"num_malicious_clients": 5
```

Number of free-rider clients. The last client IDs become malicious. For 10
clients and 5 malicious clients:

```text
honest: 0, 1, 2, 3, 4
malicious: 5, 6, 7, 8, 9
```

```json
"selected_clients_per_round": 5
```

Number of highest-anomaly clients selected for proof verification each round.

```json
"num_rounds": 6
```

Number of FL communication rounds.

```json
"train_samples": 1600
```

Total training samples divided across clients.

```json
"test_samples": 600
```

Server-side test samples used for accuracy/loss evaluation.

```json
"data_noise_scale": 1.1
```

Higher means harder/noisier synthetic images.

```json
"prototype_strength": 0.65
```

Lower means weaker class patterns, so the model converges less easily.

```json
"label_skew_major_fraction": 0.9
```

Higher means more non-IID client data.

```json
"proof_sample_count": 6
```

Number of local samples included in each selected client's proof request.

## Command-Line Override

You can override config values without editing JSON:

```powershell
python run_zkvfl.py --run-mode zkp --clients 10 --malicious-clients 5 --selected-clients 5
```
