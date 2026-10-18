"""Runnable Phase 2 vanilla FL experiment."""

import argparse
from dataclasses import replace
from pathlib import Path

from src.config.experiment_config import ExperimentConfig
from src.data.partitions import iid_partition
from src.data.synthetic import make_synthetic_classification
from src.experiments.metrics import write_metrics_csv
from src.fl.client import FederatedClient
from src.fl.server import FederatedServer, RoundResult


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Phase 2 vanilla FedAvg baseline.")
    parser.add_argument("--clients", type=int, default=None, help="Number of FL clients.")
    parser.add_argument("--rounds", type=int, default=None, help="Number of FL rounds.")
    parser.add_argument("--local-epochs", type=int, default=None, help="Local epochs per round.")
    parser.add_argument("--batch-size", type=int, default=None, help="Local training batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Local learning rate.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for metrics.")
    return parser


def main() -> None:
    config = _config_from_args(build_arg_parser().parse_args())
    metrics = run_experiment(config)

    metrics_path = config.output_dir / "metrics.csv"
    write_metrics_csv(metrics_path, metrics)

    first = metrics[0]
    last = metrics[-1]
    print("Phase 2 vanilla FL complete")
    print(f"Rounds: {config.num_rounds}")
    print(f"Clients: {config.num_clients}")
    print(f"Initial test accuracy: {first.test_accuracy:.4f}")
    print(f"Final test accuracy: {last.test_accuracy:.4f}")
    print(f"Metrics: {metrics_path}")


def run_experiment(config: ExperimentConfig) -> list[RoundResult]:
    config.validate()

    dataset = make_synthetic_classification(
        train_samples=config.train_samples,
        test_samples=config.test_samples,
        num_features=config.num_features,
        num_classes=config.num_classes,
        seed=config.seed,
    )
    client_datasets = iid_partition(
        x=dataset.x_train,
        y=dataset.y_train,
        num_clients=config.num_clients,
        seed=config.seed,
    )
    clients = [
        FederatedClient(
            dataset=client_dataset,
            num_features=config.num_features,
            num_classes=config.num_classes,
            seed=config.seed,
        )
        for client_dataset in client_datasets
    ]
    server = FederatedServer(
        clients=clients,
        test_x=dataset.x_test,
        test_y=dataset.y_test,
        config=config,
    )

    initial_loss, initial_accuracy = server.evaluate_initial_model()
    metrics = [
        RoundResult(
            round_index=0,
            train_loss=0.0,
            test_loss=initial_loss,
            test_accuracy=initial_accuracy,
        )
    ]

    for round_index in range(1, config.num_rounds + 1):
        metrics.append(server.run_round(round_index))

    return metrics


def _config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    config = ExperimentConfig()
    updates = {}
    if args.clients is not None:
        updates["num_clients"] = args.clients
    if args.rounds is not None:
        updates["num_rounds"] = args.rounds
    if args.local_epochs is not None:
        updates["local_epochs"] = args.local_epochs
    if args.batch_size is not None:
        updates["batch_size"] = args.batch_size
    if args.lr is not None:
        updates["learning_rate"] = args.lr
    if args.seed is not None:
        updates["seed"] = args.seed
    if args.output_dir is not None:
        updates["output_dir"] = args.output_dir
    return replace(config, **updates)
