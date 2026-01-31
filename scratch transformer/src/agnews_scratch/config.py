# model size configs for scratch transformer

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class ModelConfig:
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    intermediate_size: int
    dropout: float
    vocab_size: int = 30522
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 0
    num_labels: int = 4


# label id mapping
LABEL2ID = {
    "World": 0,
    "Sports": 1,
    "Business": 2,
    "Sci/Tech": 3
}

ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# small medium big configs
MODEL_CONFIGS = {
    "small": ModelConfig(
        num_hidden_layers=4,
        hidden_size=256,
        num_attention_heads=4,
        intermediate_size=1024,
        dropout=0.1,
    ),
    "medium": ModelConfig(
        num_hidden_layers=8,
        hidden_size=512,
        num_attention_heads=8,
        intermediate_size=2048,
        dropout=0.1,
    ),
    "big": ModelConfig(
        num_hidden_layers=24,
        hidden_size=1024,
        num_attention_heads=16,
        intermediate_size=4096,
        dropout=0.1,
    ),
}


def get_model_config(model_size: str) -> ModelConfig:
    if model_size not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model_size: {model_size}. "
            f"Must be one of {list(MODEL_CONFIGS.keys())}"
        )
    return MODEL_CONFIGS[model_size]


def config_to_dict(config: ModelConfig) -> Dict[str, Any]:
    # turn ModelConfig into dict for BertConfig
    return {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "intermediate_size": config.intermediate_size,
        "hidden_act": "gelu",
        "hidden_dropout_prob": config.dropout,
        "attention_probs_dropout_prob": config.dropout,
        "max_position_embeddings": config.max_position_embeddings,
        "type_vocab_size": config.type_vocab_size,
        "initializer_range": config.initializer_range,
        "layer_norm_eps": config.layer_norm_eps,
        "pad_token_id": config.pad_token_id,
        "num_labels": config.num_labels,
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
    }
