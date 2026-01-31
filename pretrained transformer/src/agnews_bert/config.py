# config defaults and label mappings
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    # model config defaults
    model_name: str = "bert-base-uncased"
    num_labels: int = 4
    max_length: int = 128


@dataclass
class TrainingConfig:
    # training config defaults
    output_dir: str = "outputs"
    run_name: str = "bert_base_agnews"
    num_epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    fp16: bool = False
    early_stopping: bool = False
    early_stopping_patience: int = 3
    validation_split: float = 0.1
    seed: int = 42


LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_NAMES)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(LABEL_NAMES)}
