# build scratch bert from config

from copy import deepcopy

from transformers import (
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from agnews_scratch.config import ModelConfig, config_to_dict, get_model_config


def build_scratch_model(
    model_size: str,
    tokenizer: PreTrainedTokenizer
) -> PreTrainedModel:
    config_dict = deepcopy(get_model_config(model_size))
    config_dict.vocab_size = len(tokenizer)
    bert_config_dict = config_to_dict(config_dict)
    config = BertConfig(**bert_config_dict)
    model = BertForSequenceClassification(config)
    return model


def load_tokenizer(tokenizer_name: str = "bert-base-uncased") -> PreTrainedTokenizer:
    return AutoTokenizer.from_pretrained(tokenizer_name)
