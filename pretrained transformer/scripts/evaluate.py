#!/usr/bin/env python3
# evaluate and error analysis
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.metrics import classification_report
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

# add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agnews_bert.config import ID_TO_LABEL, LABEL_NAMES
from agnews_bert.data import get_data_collator, load_agnews_dataset, preprocess_function
from agnews_bert.metrics import compute_metrics, get_confusion_matrix, print_confusion_matrix
from agnews_bert.modeling import load_model_and_tokenizer
from agnews_bert.utils import load_json, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="evaluate on test set")
    parser.add_argument("--model_dir", type=str, required=True, help="model dir")
    parser.add_argument("--model_name", type=str, default=None, help="HF model name")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--max_length", type=int, default=128, help="max seq length")
    parser.add_argument("--output_dir", type=str, default=None, help="metrics out dir")
    parser.add_argument("--save_analysis", action="store_true", help="save error analysis")
    parser.add_argument("--max_misclassified", type=int, default=100, help="max misclassified rows")
    parser.add_argument("--max_low_confidence", type=int, default=100, help="max low conf rows")
    return parser.parse_args()


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    # stable softmax over logits
    logits = logits.astype(np.float64)
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    sum_exp = np.sum(exp_logits, axis=1, keepdims=True)
    return exp_logits / sum_exp


def save_confusion_matrices(
    cm: np.ndarray,
    label_names: List[str],
    analysis_dir: Path,
) -> None:
    # save counts and row normalized cm to csv
    analysis_dir.mkdir(parents=True, exist_ok=True)

    counts_path = analysis_dir / "confusion_matrix_counts.csv"
    normalized_path = analysis_dir / "confusion_matrix_normalized.csv"

    with counts_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["# Confusion matrix (counts). Rows=true labels, columns=predicted labels."]
        )
        header = ["true_label"] + [f"pred_{name}" for name in label_names]
        writer.writerow(header)
        for i, true_name in enumerate(label_names):
            row = [true_name] + [int(cm[i, j]) for j in range(len(label_names))]
            writer.writerow(row)

    with normalized_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "# Row-normalized confusion matrix. "
                "Rows=true labels, columns=predicted labels. Each row sums to 1.0."
            ]
        )
        header = ["true_label"] + [f"pred_{name}" for name in label_names]
        writer.writerow(header)
        for i, true_name in enumerate(label_names):
            row_sum = cm[i].sum()
            if row_sum == 0:
                normalized = [0.0 for _ in label_names]
            else:
                normalized = [cm[i, j] / row_sum for j in range(len(label_names))]
            row = [true_name] + [f"{val:.6f}" for val in normalized]
            writer.writerow(row)

    print(f"cm saved {counts_path} {normalized_path}")


def save_classification_reports(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    label_names: List[str],
    analysis_dir: Path,
) -> None:
    # save sklearn report as json and txt
    analysis_dir.mkdir(parents=True, exist_ok=True)
    json_path = analysis_dir / "classification_report.json"
    txt_path = analysis_dir / "classification_report.txt"

    report_dict = classification_report(
        true_labels,
        pred_labels,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    report_text = classification_report(
        true_labels,
        pred_labels,
        target_names=label_names,
        digits=4,
        zero_division=0,
    )
    with txt_path.open("w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"report saved {json_path} {txt_path}")


def build_example_rows(
    texts: List[str],
    indices: List[int],
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    probs: np.ndarray,
) -> List[dict]:
    # one row per example with index text labels probs
    rows = []
    for idx, text, y_true, y_pred, prob_vec in zip(
        indices, texts, true_labels, pred_labels, probs
    ):
        prob_vec = prob_vec.tolist()
        confidence = float(prob_vec[int(y_pred)])
        row = {
            "index": int(idx),
            "text": text,
            "true_label_id": int(y_true),
            "true_label_name": ID_TO_LABEL[int(y_true)],
            "pred_label_id": int(y_pred),
            "pred_label_name": ID_TO_LABEL[int(y_pred)],
            "confidence": confidence,
            "prob_world": float(prob_vec[0]),
            "prob_sports": float(prob_vec[1]),
            "prob_business": float(prob_vec[2]),
            "prob_sci_tech": float(prob_vec[3]),
        }
        rows.append(row)
    return rows


def save_misclassified_and_low_confidence(
    test_dataset,
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    probs: np.ndarray,
    analysis_dir: Path,
    max_misclassified: int,
    max_low_confidence: int,
) -> None:
    # write misclassified and low confidence csvs
    analysis_dir.mkdir(parents=True, exist_ok=True)
    texts: List[str] = test_dataset["text"]
    if "index" in test_dataset.column_names:
        indices: List[int] = test_dataset["index"]
    else:
        indices = list(range(len(test_dataset)))

    rows = build_example_rows(texts, indices, true_labels, pred_labels, probs)
    misclassified = [r for r in rows if r["true_label_id"] != r["pred_label_id"]]
    misclassified.sort(key=lambda r: r["confidence"], reverse=True)
    if max_misclassified is not None and max_misclassified > 0:
        misclassified = misclassified[:max_misclassified]

    misclassified_path = analysis_dir / "misclassified.csv"
    with misclassified_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "text",
                "true_label_id",
                "true_label_name",
                "pred_label_id",
                "pred_label_name",
                "confidence",
                "prob_world",
                "prob_sports",
                "prob_business",
                "prob_sci_tech",
            ]
        )
        for r in misclassified:
            writer.writerow(
                [
                    r["index"],
                    r["text"],
                    r["true_label_id"],
                    r["true_label_name"],
                    r["pred_label_id"],
                    r["pred_label_name"],
                    f"{r['confidence']:.6f}",
                    f"{r['prob_world']:.6f}",
                    f"{r['prob_sports']:.6f}",
                    f"{r['prob_business']:.6f}",
                    f"{r['prob_sci_tech']:.6f}",
                ]
            )

    low_confidence = sorted(rows, key=lambda r: r["confidence"])
    if max_low_confidence is not None and max_low_confidence > 0:
        low_confidence = low_confidence[:max_low_confidence]

    low_confidence_path = analysis_dir / "low_confidence.csv"
    with low_confidence_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "text",
                "true_label_id",
                "true_label_name",
                "pred_label_id",
                "pred_label_name",
                "confidence",
                "prob_world",
                "prob_sports",
                "prob_business",
                "prob_sci_tech",
            ]
        )
        for r in low_confidence:
            writer.writerow(
                [
                    r["index"],
                    r["text"],
                    r["true_label_id"],
                    r["true_label_name"],
                    r["pred_label_id"],
                    r["pred_label_name"],
                    f"{r['confidence']:.6f}",
                    f"{r['prob_world']:.6f}",
                    f"{r['prob_sports']:.6f}",
                    f"{r['prob_business']:.6f}",
                    f"{r['prob_sci_tech']:.6f}",
                ]
            )

    print(f"misclassified {misclassified_path} low_conf {low_confidence_path}")


def main():
    args = parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise ValueError(f"Model directory does not exist: {model_dir}")

    print(f"load {model_dir}")

    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model_name or "bert-base-uncased",
        model_dir=str(model_dir),
    )

    label_mapping_path = model_dir / "label_mapping.json"
    if label_mapping_path.exists():
        label_mapping = load_json(str(label_mapping_path))
    else:
        label_mapping = ID_TO_LABEL

    print("load test data...")
    raw_dataset = load_agnews_dataset()
    test_raw = raw_dataset["test"]

    if "index" not in test_raw.column_names:
        test_raw = test_raw.add_column("index", list(range(len(test_raw))))

    test_dataset = test_raw.map(
        lambda x: preprocess_function(x, tokenizer, args.max_length),
        batched=True,
    )
    print(f"test n={len(test_dataset)}")

    data_collator = get_data_collator(tokenizer)
    training_args = TrainingArguments(
        output_dir=str(model_dir / "eval_temp"),
        per_device_eval_batch_size=args.batch_size,
        fp16=False,
        report_to=[],
    )

    def compute_metrics_fn(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return compute_metrics(predictions, labels, LABEL_NAMES)

    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
    )

    print("eval...")
    eval_results = trainer.evaluate()
    print("predict...")
    prediction_output = trainer.predict(test_dataset)
    logits = prediction_output.predictions
    true_labels = prediction_output.label_ids
    probs = softmax_logits(logits)
    pred_labels = np.argmax(probs, axis=1)

    cm, _ = get_confusion_matrix(pred_labels, true_labels, LABEL_NAMES)
    print(f"acc {eval_results['eval_accuracy']:.4f} macro_f1 {eval_results['eval_macro_f1']:.4f}")
    for label_name in LABEL_NAMES:
        label_lower = label_name.lower()
        p = eval_results.get(f"eval_{label_lower}_precision", 0.0)
        r = eval_results.get(f"eval_{label_lower}_recall", 0.0)
        f1 = eval_results.get(f"eval_{label_lower}_f1", 0.0)
        print(f"  {label_name} p={p:.4f} r={r:.4f} f1={f1:.4f}")
    print_confusion_matrix(cm, LABEL_NAMES)

    metrics_dict = {
        "accuracy": float(eval_results["eval_accuracy"]),
        "macro_f1": float(eval_results["eval_macro_f1"]),
        "per_class": {},
    }

    for label_name in LABEL_NAMES:
        label_lower = label_name.lower()
        metrics_dict["per_class"][label_name] = {
            "precision": float(
                eval_results.get(f"eval_{label_lower}_precision", 0.0)
            ),
            "recall": float(eval_results.get(f"eval_{label_lower}_recall", 0.0)),
            "f1": float(eval_results.get(f"eval_{label_lower}_f1", 0.0)),
        }

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = model_dir.parent

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "metrics_test.json"
    save_json(metrics_dict, str(metrics_file))
    print(f"metrics {metrics_file}")

    if args.save_analysis:
        analysis_dir = model_dir / "analysis"
        save_confusion_matrices(cm, LABEL_NAMES, analysis_dir)
        save_classification_reports(true_labels, pred_labels, LABEL_NAMES, analysis_dir)
        save_misclassified_and_low_confidence(
            test_dataset=test_dataset,
            true_labels=true_labels,
            pred_labels=pred_labels,
            probs=probs,
            analysis_dir=analysis_dir,
            max_misclassified=args.max_misclassified,
            max_low_confidence=args.max_low_confidence,
        )

    temp_dir = model_dir / "eval_temp"
    if temp_dir.exists():
        import shutil

        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    main()

