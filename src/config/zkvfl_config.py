"""Configuration for the zkVFL prototype."""

import json
from dataclasses import dataclass
from dataclasses import fields
from pathlib import Path


@dataclass(frozen=True)
class ZKVFLConfig:
    seed: int = 7
    run_mode: str = "all"
    num_clients: int = 6
    num_rounds: int = 12
    local_epochs: int = 1
    batch_size: int = 24
    learning_rate: float = 0.04
    train_samples: int = 720
    test_samples: int = 240
    image_size: int = 8
    num_classes: int = 3
    conv_filters: int = 4
    data_noise_scale: float = 0.35
    prototype_strength: float = 1.00
    label_skew_major_fraction: float = 0.70
    num_malicious_clients: int = 3
    attacker_ratio: float = 0.50
    attack_type: str = "disguised"
    attack_noise_scale: float = 1.00
    partition_mode: str = "label_skew"
    selected_clients_per_round: int = 3
    proof_sample_count: int = 4
    layer_threshold: float = 0.10
    anomaly_decay: float = 0.70
    pass_probability_decay: float = 0.60
    output_dir: Path = Path("outputs/zkvfl")

    def validate(self) -> None:
        if self.num_clients <= 1:
            raise ValueError("num_clients must be greater than 1")
        if self.run_mode not in {"all", "zkp", "no_attack", "attacked_fedavg"}:
            raise ValueError("run_mode must be all, zkp, no_attack, or attacked_fedavg")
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
        if self.image_size < 4:
            raise ValueError("image_size must be at least 4")
        if not 2 <= self.num_classes <= 4:
            raise ValueError("num_classes must be between 2 and 4")
        if self.conv_filters <= 0:
            raise ValueError("conv_filters must be positive")
        if self.data_noise_scale < 0:
            raise ValueError("data_noise_scale must be non-negative")
        if self.prototype_strength <= 0:
            raise ValueError("prototype_strength must be positive")
        if not 0 < self.label_skew_major_fraction < 1:
            raise ValueError("label_skew_major_fraction must be in (0, 1)")
        if not 0 <= self.num_malicious_clients < self.num_clients:
            raise ValueError("num_malicious_clients must be between 0 and num_clients - 1")
        if not 0 <= self.attacker_ratio < 1:
            raise ValueError("attacker_ratio must be in [0, 1)")
        if self.attack_type not in {"simple", "delta", "disguised"}:
            raise ValueError("attack_type must be simple, delta, or disguised")
        if self.partition_mode not in {"iid", "label_skew"}:
            raise ValueError("partition_mode must be iid or label_skew")
        if not 1 <= self.selected_clients_per_round <= self.num_clients:
            raise ValueError("selected_clients_per_round must be between 1 and num_clients")
        if self.proof_sample_count <= 0:
            raise ValueError("proof_sample_count must be positive")
        if not 0 <= self.layer_threshold <= 1:
            raise ValueError("layer_threshold must be in [0, 1]")
        if not 0 < self.anomaly_decay < 1:
            raise ValueError("anomaly_decay must be in (0, 1)")
        if not 0 < self.pass_probability_decay < 1:
            raise ValueError("pass_probability_decay must be in (0, 1)")


def load_zkvfl_config(path: Path) -> ZKVFLConfig:
    """Load editable experiment settings from JSON."""

    with path.open("r", encoding="utf-8") as handle:
        raw_config = json.load(handle)

    allowed_fields = {field.name for field in fields(ZKVFLConfig)}
    unknown_fields = set(raw_config) - allowed_fields
    if unknown_fields:
        unknown = ", ".join(sorted(unknown_fields))
        raise ValueError(f"unknown config fields in {path}: {unknown}")

    if "output_dir" in raw_config:
        raw_config["output_dir"] = Path(raw_config["output_dir"])

    return ZKVFLConfig(**raw_config)
