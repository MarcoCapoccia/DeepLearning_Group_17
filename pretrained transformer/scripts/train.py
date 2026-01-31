#!/usr/bin/env python3
# train script for AG News
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agnews_bert.config import ID_TO_LABEL, LABEL_NAMES, LABEL_TO_ID
from agnews_bert.data import get_data_collator, prepare_datasets
from agnews_bert.metrics import compute_metrics
from agnews_bert.modeling import load_sequence_classifier, load_tokenizer
from agnews_bert.utils import set_seed


class TeeOutput:
    # tee stdout stderr to file and terminal
    def __init__(self, file_path: Path):
        self.file = open(file_path, "w", encoding="utf-8")
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def write(self, text: str):
        # write to file and stdout
        self.file.write(text)
        self.file.flush()
        self.stdout.write(text)
        self.stdout.flush()

    def flush(self):
        # flush file and stdout
        self.file.flush()
        self.stdout.flush()

    def close(self):
        # close log file
        self.file.close()

    def __enter__(self):
        # redirect stdout stderr to self
        sys.stdout = self
        sys.stderr = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # restore stdout stderr
        sys.stdout = self.stdout
        sys.stderr = self.stderr
        self.close()

    def isatty(self) -> bool:
        # for libraries that check stdout.isatty
        try:
            return self.stdout.isatty()
        except AttributeError:
            return False


class MetricsLoggingCallback(TrainerCallback):
    # log val loss accuracy macro f1 after each eval
    def __init__(self):
        self.best_metric = None
        self.best_epoch = None
        self.best_step = None

    def on_evaluate(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        eval_loss = logs.get("eval_loss", None)
        eval_accuracy = logs.get("eval_accuracy", None)
        eval_macro_f1 = logs.get("eval_macro_f1", None)

        current_epoch = int(state.epoch) if state.epoch else None
        current_step = state.global_step

        print(f"val epoch {current_epoch} loss {eval_loss:.4f} acc {eval_accuracy:.4f} macro_f1 {eval_macro_f1:.4f}")
        if eval_macro_f1 is not None:
            if self.best_metric is None or eval_macro_f1 > self.best_metric:
                self.best_metric = eval_macro_f1
                self.best_epoch = current_epoch
                self.best_step = current_step
                print("  new best")
            else:
                print(f"  best so far {self.best_metric:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="train AG News classifier")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", help="HF model name")
    parser.add_argument("--output_dir", type=str, default="outputs", help="output dir")
    parser.add_argument("--run_name", type=str, default="agnews", help="run name (model suffix added)")
    parser.add_argument("--epochs", type=int, default=3, help="max epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="learning rate")
    parser.add_argument("--max_length", type=int, default=128, help="max seq length")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="warmup ratio")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="grad clip norm")
    parser.add_argument("--fp16", action="store_true", help="fp16")
    parser.add_argument("--early_stopping", action="store_true", help="early stop on val macro F1")
    parser.add_argument("--patience", type=int, default=2, help="early stop patience")
    parser.add_argument("--metric_for_best", type=str, default="macro_f1", help="metric for best")
    parser.add_argument("--validation_split", type=float, default=0.1, help="val fraction")
    parser.add_argument("--seed", type=int, default=42, help="seed")
    return parser.parse_args()


def main():
    args = parse_args()
    # seeds
    set_seed(args.seed)
    # run name with model suffix so runs dont overwrite
    model_suffix = args.model_name.replace("/", "-")
    full_run_name = f"{args.run_name}__{model_suffix}"
    
    run_dir = Path(args.output_dir) / full_run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir = run_dir / "best"
    best_model_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / "training.log"
    with TeeOutput(log_file):
        print(f"Logging output to: {log_file}")
        print(f"Model: {args.model_name}")
        print(f"Output directory: {run_dir}")
        print(f"Run name: {full_run_name}")
        print(f"Training configuration:")
        print(f"  Epochs: {args.epochs}")
        print(f"  Batch size: {args.batch_size}")
        print(f"  Learning rate: {args.lr}")
        print(f"  Max length: {args.max_length}")
        print(f"  Warmup ratio: {args.warmup_ratio}")
        print(f"  Weight decay: {args.weight_decay}")
        print(f"  FP16: {args.fp16}")
        print(f"  Early stopping: {args.early_stopping}")
        if args.early_stopping:
            print(f"  Early stopping patience: {args.patience}")
        print(f"  Best model metric: {args.metric_for_best}")
        print(f"  Validation split: {args.validation_split}")

        print(f"\nLoading tokenizer for {args.model_name}...")
        tokenizer = load_tokenizer(args.model_name)

        print("Loading and preprocessing datasets...")
        train_dataset, val_dataset, test_dataset = prepare_datasets(
            tokenizer=tokenizer,
            max_length=args.max_length,
            validation_split=args.validation_split,
            seed=args.seed,
        )
        print(f"train {len(train_dataset)} val {len(val_dataset)} test {len(test_dataset)}")

        print("load model...")
        model = load_sequence_classifier(
            model_name=args.model_name,
            num_labels=4,
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
        )

        data_collator = get_data_collator(tokenizer)
        steps_per_epoch = len(train_dataset) // args.batch_size
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = int(total_steps * args.warmup_ratio)

        metric_name = f"eval_{args.metric_for_best}"
        if args.metric_for_best == "macro_f1":
            metric_name = "eval_macro_f1"

        training_args = TrainingArguments(
            output_dir=str(run_dir),
            run_name=full_run_name,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            learning_rate=args.lr,
            warmup_steps=warmup_steps,
            weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm,
            fp16=args.fp16,
            logging_dir=str(run_dir / "logs"),
            logging_steps=100,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model=metric_name,
            greater_is_better=True,
            seed=args.seed,
            data_seed=args.seed,
            report_to=[],
        )

        def compute_metrics_fn(eval_pred):
            predictions, labels = eval_pred
            predictions = np.argmax(predictions, axis=1)
            return compute_metrics(predictions, labels, LABEL_NAMES)

        callbacks = [MetricsLoggingCallback()]
        if args.early_stopping:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=args.patience,
                )
            )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            compute_metrics=compute_metrics_fn,
            callbacks=callbacks,
        )

        print("train...")

        train_result = trainer.train()

        best_metric_value = None
        best_checkpoint = None
        if hasattr(trainer.state, "best_metric"):
            best_metric_value = trainer.state.best_metric
        if hasattr(trainer.state, "best_model_checkpoint"):
            best_checkpoint = trainer.state.best_model_checkpoint

        print("save best...")
        trainer.save_model(str(best_model_dir))
        tokenizer.save_pretrained(str(best_model_dir))

        with open(best_model_dir / "label_mapping.json", "w") as f:
            json.dump(ID_TO_LABEL, f, indent=2)

        expected_total_steps = steps_per_epoch * args.epochs
        early_stopped = args.early_stopping and trainer.state.global_step < expected_total_steps

        training_summary = {
            "best_metric": float(best_metric_value) if best_metric_value is not None else None,
            "best_checkpoint": str(best_checkpoint) if best_checkpoint else None,
            "total_epochs": int(trainer.state.epoch) if trainer.state.epoch else args.epochs,
            "total_steps": trainer.state.global_step,
            "early_stopped": early_stopped,
        }
        with open(run_dir / "training_summary.json", "w") as f:
            json.dump(training_summary, f, indent=2)

        val_metrics = trainer.evaluate()
        print(f"best val macro_f1 {val_metrics.get('eval_macro_f1', 0):.4f} acc {val_metrics.get('eval_accuracy', 0):.4f}")
        print(f"best saved {best_model_dir} log {log_file}")


if __name__ == "__main__":
    main()

