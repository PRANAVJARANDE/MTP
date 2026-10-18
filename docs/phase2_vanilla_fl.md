# Phase 2: Vanilla Federated Learning Baseline

Phase 2 implements only the clean FedAvg baseline. It intentionally excludes:

- free-rider attacks
- anomaly scoring
- verification sampling
- ZKP proof generation
- ReMPoT
- reputation, digital twin, and bias-aware extensions

## Implemented Components

```text
src/config/experiment_config.py
src/data/synthetic.py
src/data/partitions.py
src/models/softmax_regression.py
src/fl/client.py
src/fl/server.py
src/fl/aggregation.py
src/experiments/runner.py
src/experiments/metrics.py
run_phase2.py
```

## Workflow

```text
1. Generate a small synthetic multiclass dataset.
2. Split training data IID across clients.
3. Initialize a global softmax regression model.
4. Broadcast global parameters to each client.
5. Each client trains locally with mini-batch gradient descent.
6. The server aggregates client models with FedAvg.
7. The server evaluates global test loss and accuracy.
8. Round metrics are written to CSV.
```

## FedAvg Equation

```text
theta_{t+1} = sum_i (M_i / N) * theta_i^{t+1}
```

In code:

- `M_i` is `ClientUpdate.sample_count`
- `theta_i` is `ClientUpdate.params`
- aggregation is implemented in `src/fl/aggregation.py`

## Run Command

```powershell
python run_phase2.py
```

Optional:

```powershell
python run_phase2.py --clients 10 --rounds 20 --local-epochs 1 --lr 0.1
```

## Expected Result

The initial model should start near random accuracy. Accuracy should improve
quickly over FL rounds because the synthetic data is intentionally learnable.

This confirms that the server-client training loop, local training, FedAvg, and
metric recording are working before Phase 3 introduces non-IID behavior.
