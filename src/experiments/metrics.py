"""Metric persistence for Phase 2."""

import csv
from dataclasses import asdict
from pathlib import Path

from src.fl.server import RoundResult


def write_metrics_csv(path: Path, metrics: list[RoundResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["round_index", "train_loss", "test_loss", "test_accuracy"],
        )
        writer.writeheader()
        for row in metrics:
            writer.writerow(asdict(row))
