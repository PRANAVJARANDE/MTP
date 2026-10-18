# zkVFL configuration

The runner reads `configs/zkvfl_nova.json` by default:

```powershell
python run_zkvfl.py --config configs/zkvfl_nova.json
```

The `tiny-cnn-q256-v2` circuit fixes `image_size=4`, `conv_filters=1`,
`num_classes=2`, `batch_size=1` and `learning_rate=0.0625`. Other architectures
require a matching circuit and training implementation; incompatible settings
are rejected explicitly.

| Setting | Meaning |
| --- | --- |
| `run_mode` | `zkp` for defended training; `no_attack` or `attacked_fedavg` for a baseline; `all` runs all three with the same integer CNN |
| `num_clients`, `num_malicious_clients` | Total clients and simulated free riders; the last client IDs are malicious |
| `selected_clients_per_round` | Normal random audit budget; forced failed clients can exceed it |
| `num_rounds`, `local_epochs` | FL rounds and local sample-wise SGD epochs |
| `train_samples`, `test_samples` | Synthetic dataset sizes |
| `proof_sample_count` | Distinct random samples per checked client, capped at its data size; maximum 8 |
| `layer_threshold` | Select logical layers with normalized L2 importance strictly above this threshold |
| `pass_probability_decay` | Persistent sampling-weight multiplier after successful verification |
| `anomaly_decay` | Historical anomaly-score decay |
| `partition_mode` | `iid` or `label_skew` |
| `label_skew_major_fraction` | Controls label-skew partitioning; defaults to 0.70 |
| `attack_type` | `simple`, `delta` or `disguised` fabricated updates |
| `attack_noise_scale` | Scale of fabricated parameter changes |
| `data_noise_scale`, `prototype_strength` | Difficulty of the synthetic image dataset |
| `seed` | Reproducible data and training schedules; audit choices use independent OS randomness |
| `output_dir` | Output root, defaults to `outputs/nova`; the runner stores results in a profile subfolder such as `outputs/nova/tiny-cnn-q256-v2` |

```powershell
python run_zkvfl.py --rounds 2 --clients 3 --malicious-clients 1 --selected-clients 2
```

See [the proof specification](../docs/recursive_zk.md) for exact layer-importance
semantics, fixed-point arithmetic, sampled verification coverage and testing.

SGD rounds signed updates to nearest, with exact half ties away from zero.
This arithmetic is fixed by the v2 circuit. Rebuild the prover after a profile
update; it rejects a trainer/prover profile mismatch before processing samples.
