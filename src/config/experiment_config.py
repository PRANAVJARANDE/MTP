"""Experiment configuration for Phase 2 vanilla FL."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    """Settings for a CPU-friendly vanilla federated learning run."""

    seed: int = 42
    num_clients: int = 5
    num_rounds: int = 15
    local_epochs: int = 1
    batch_size: int = 32
    learning_rate: float = 0.15
    train_samples: int = 1500
    test_samples: int = 500
    num_features: int = 20
    num_classes: int = 3
    output_dir: Path = Path("outputs/phase2")

    def validate(self) -> None:
        if self.num_clients <= 0:
            raise ValueError("num_clients must be positive")
        if self.num_rounds <= 0:
            raise ValueError("num_rounds must be positive")
        if self.local_epochs <= 0:
            raise ValueError("local_epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.train_samples < self.num_clients:
            raise ValueError("train_samples must be at least num_clients")
        if self.test_samples <= 0:
            raise ValueError("test_samples must be positive")
        if self.num_features <= 0:
            raise ValueError("num_features must be positive")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
