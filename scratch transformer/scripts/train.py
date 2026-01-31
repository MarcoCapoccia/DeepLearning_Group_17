#!/usr/bin/env python3
# train scratch small medium big on ag news

import argparse
import json
import os

import numpy as np
import torch
from transformers import (
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

from agnews_scratch.data import (
    create_validation_split,
    get_data_collator,
    load_agnews_dataset,
    prepare_datasets,
)
from agnews_scratch.metrics import compute_metrics
from agnews_scratch.modeling import build_scratch_model, load_tokenizer
from agnews_scratch.utils import ensure_dir, get_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="train on ag news")
    parser.add_argument("--model_size", type=str, required=True, choices=["small", "medium", "big"], help="small medium big")
    parser.add_argument("--max_length", type=int, default=128, help="max seq length")
    parser.add_argument("--validation_ratio", type=float, default=0.1, help="val split ratio")
    parser.add_argument("--output_dir", type=str, default="outputs", help="out dir")
    parser.add_argument("--run_name", type=str, required=True, help="run name")
    parser.add_argument("--epochs", type=int, default=10, help="epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="warmup ratio")
    parser.add_argument("--seed", type=int, default=42, help="seed")
    parser.add_argument("--fp16", action="store_true", help="fp16")
    parser.add_argument("--gradient_checkpointing", action="store_true", help="grad checkpointing")
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="grad accum steps")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="grad clip norm")
    parser.add_argument("--early_stopping", action="store_true", help="early stop")
    parser.add_argument("--patience", type=int, default=3, help="early stop patience")
    parser.add_argument("--save_total_limit", type=int, default=3, help="max checkpoints")
    return parser.parse_args()


def main():
    args = parse_args()

    set_seed(args.seed)
    device = get_device()
    print("device:", device)

    print("tokenizer")
    tokenizer = load_tokenizer()

    print("model", args.model_size)
    model = build_scratch_model(args.model_size, tokenizer)
    model.to(device)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("gradient checkpointing on")

    print("dataset")
    train_dataset, test_dataset = load_agnews_dataset()

    print("val split")
    train_dataset, validation_dataset = create_validation_split(
        train_dataset,
        validation_ratio=args.validation_ratio,
        seed=args.seed
    )

    print("tokenize")
    train_tokenized, validation_tokenized, test_tokenized = prepare_datasets(
        train_dataset,
        validation_dataset,
        test_dataset,
        tokenizer,
        max_length=args.max_length
    )

    data_collator = get_data_collator(tokenizer)

    model_output_dir = os.path.join(args.output_dir, f"{args.run_name}__scratch_{args.model_size}")
    best_model_dir = os.path.join(model_output_dir, "best")
    ensure_dir(model_output_dir)

    training_args = TrainingArguments(
        output_dir=model_output_dir,
        run_name=f"{args.run_name}__scratch_{args.model_size}",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_dir=os.path.join(model_output_dir, "logs"),
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        fp16=args.fp16 and torch.cuda.is_available(),
        gradient_accumulation_steps=args.grad_accum_steps,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        report_to="none",
    )

    def compute_metrics_fn(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return compute_metrics(predictions, labels)

    callbacks = []
    if args.early_stopping:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.patience,
                early_stopping_threshold=0.0
            )
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=validation_tokenized,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=callbacks,
    )

    print("train")
    train_result = trainer.train()

    print("save best")
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)

    train_metrics = train_result.metrics
    metrics_file = os.path.join(model_output_dir, "metrics_train.json")
    with open(metrics_file, "w") as f:
        json.dump(train_metrics, f, indent=2)

    log_history = trainer.state.log_history
    log_file = os.path.join(model_output_dir, "training_log.json")
    with open(log_file, "w") as f:
        json.dump(log_history, f, indent=2)

    print("done")
    print("best:", best_model_dir)
    print("metrics:", metrics_file)
    print("log:", log_file)


if __name__ == "__main__":
    main()
