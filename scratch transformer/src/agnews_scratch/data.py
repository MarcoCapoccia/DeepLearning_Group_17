# load ag news and tokenize

from typing import Dict, Tuple

from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedTokenizer,
)

from agnews_scratch.config import LABEL2ID


def load_agnews_dataset() -> Tuple[Dataset, Dataset]:
    dataset = load_dataset("ag_news")
    train_dataset = dataset["train"]
    test_dataset = dataset["test"]
    return train_dataset, test_dataset


def create_validation_split(
    train_dataset: Dataset,
    validation_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[Dataset, Dataset]:
    split_dataset = train_dataset.train_test_split(
        test_size=validation_ratio,
        seed=seed
    )
    return split_dataset["train"], split_dataset["test"]


def get_tokenizer(tokenizer_name: str = "bert-base-uncased") -> PreTrainedTokenizer:
    return AutoTokenizer.from_pretrained(tokenizer_name)


def tokenize_function(
    examples: Dict,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 128
) -> Dict:
    texts = examples["text"]
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    return tokenized


def prepare_datasets(
    train_dataset: Dataset,
    validation_dataset: Dataset,
    test_dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 128
) -> Tuple[Dataset, Dataset, Dataset]:
    def tokenize_and_rename_labels(examples):
        tokenized = tokenize_function(examples, tokenizer, max_length)
        if 'label' in examples:
            tokenized['labels'] = examples['label']
        return tokenized

    columns_to_remove = [col for col in train_dataset.column_names if col != 'label']

    train_tokenized = train_dataset.map(
        tokenize_and_rename_labels,
        batched=True,
        remove_columns=columns_to_remove
    )

    validation_columns_to_remove = [col for col in validation_dataset.column_names if col != 'label']
    validation_tokenized = validation_dataset.map(
        tokenize_and_rename_labels,
        batched=True,
        remove_columns=validation_columns_to_remove
    )

    test_columns_to_remove = [col for col in test_dataset.column_names if col != 'label']
    test_tokenized = test_dataset.map(
        tokenize_and_rename_labels,
        batched=True,
        remove_columns=test_columns_to_remove
    )

    return train_tokenized, validation_tokenized, test_tokenized


def get_data_collator(tokenizer: PreTrainedTokenizer) -> DataCollatorWithPadding:
    return DataCollatorWithPadding(tokenizer=tokenizer)
