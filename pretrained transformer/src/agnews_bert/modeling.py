# load tokenizer and sequence classifier
from pathlib import Path
from typing import Dict, Optional, Tuple

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)


def load_tokenizer(model_name: str) -> PreTrainedTokenizer:
    # HF tokenizer with use_fast
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def load_sequence_classifier(
    model_name: str,
    num_labels: int = 4,
    id2label: Optional[Dict[int, str]] = None,
    label2id: Optional[Dict[str, int]] = None,
    model_dir: Optional[str] = None,
) -> PreTrainedModel:
    # from saved dir or HF with label mappings
    if model_dir and Path(model_dir).exists():
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    else:
        model_kwargs = {"num_labels": num_labels}
        if id2label is not None:
            model_kwargs["id2label"] = id2label
        if label2id is not None:
            model_kwargs["label2id"] = label2id
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, **model_kwargs
        )
    return model


def load_model_and_tokenizer(
    model_name: str = "bert-base-uncased",
    num_labels: int = 4,
    model_dir: Optional[str] = None,
    id2label: Optional[Dict[int, str]] = None,
    label2id: Optional[Dict[str, int]] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    # load both from dir or HF
    if model_dir and Path(model_dir).exists():
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    else:
        tokenizer = load_tokenizer(model_name)
        model = load_sequence_classifier(
            model_name=model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )
    return model, tokenizer


def save_model_and_tokenizer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    save_dir: str,
    label_mapping: dict,
) -> None:
    # save model tokenizer and label_mapping json
    import json
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    with open(Path(save_dir) / "label_mapping.json", "w") as f:
        json.dump(label_mapping, f, indent=2)
