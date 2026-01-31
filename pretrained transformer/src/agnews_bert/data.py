# load dataset split tokenize
from typing import Dict, Tuple

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding


def load_agnews_dataset() -> DatasetDict:
    # load ag_news from HF
    dataset = load_dataset("ag_news")
    return dataset


def create_validation_split(
    train_dataset: Dataset, validation_split: float = 0.1, seed: int = 42
) -> Tuple[Dataset, Dataset]:
    # split train into train and val with fixed seed
    split_dataset = train_dataset.train_test_split(
        test_size=validation_split, seed=seed
    )
    return split_dataset["train"], split_dataset["test"]


def preprocess_function(
    examples: Dict, tokenizer: AutoTokenizer, max_length: int = 128, track_truncation: bool = False
) -> Dict:
    # tokenize batch with truncation
    texts = examples["text"]
    if isinstance(texts, str):
        texts = [texts]

    if track_truncation:
        original_tokenized = tokenizer(texts, truncation=False, padding=False, add_special_tokens=True)
        original_lengths = [len(ids) for ids in original_tokenized["input_ids"]]

    tokenized = tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=max_length,
    )

    if track_truncation:
        truncated_lengths = [len(ids) for ids in tokenized["input_ids"]]
        percentages = [
            (trunc_len / orig_len * 100) if orig_len > 0 else 100.0
            for trunc_len, orig_len in zip(truncated_lengths, original_lengths)
        ]
        tokenized["_truncation_percentages"] = percentages

    return tokenized


def prepare_datasets(
    tokenizer: AutoTokenizer,
    max_length: int = 128,
    validation_split: float = 0.1,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset]:
    # load split tokenize and report avg truncation
    dataset_dict = load_agnews_dataset()
    train_dataset, val_dataset = create_validation_split(
        dataset_dict["train"], validation_split=validation_split, seed=seed
    )
    test_dataset = dataset_dict["test"]

    def process_dataset(dataset, dataset_name):
        all_percentages = []

        def preprocess_with_tracking(examples):
            result = preprocess_function(examples, tokenizer, max_length, track_truncation=True)
            if "_truncation_percentages" in result:
                all_percentages.extend(result["_truncation_percentages"])
                del result["_truncation_percentages"]
            return result

        columns_to_remove = [col for col in dataset.column_names if col != "label"]
        processed_dataset = dataset.map(
            preprocess_with_tracking,
            batched=True,
            remove_columns=columns_to_remove,
        )

        if all_percentages:
            avg = sum(all_percentages) / len(all_percentages)
            print(f"  {dataset_name} avg truncation {avg:.2f}% (max_len {max_length})")

        return processed_dataset

    train_dataset = process_dataset(train_dataset, "Train")
    val_dataset = process_dataset(val_dataset, "Validation")
    test_dataset = process_dataset(test_dataset, "Test")

    return train_dataset, val_dataset, test_dataset


def get_data_collator(tokenizer: AutoTokenizer) -> DataCollatorWithPadding:
    # dynamic padding collator
    return DataCollatorWithPadding(tokenizer=tokenizer)
