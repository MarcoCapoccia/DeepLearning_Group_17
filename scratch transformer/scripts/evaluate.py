#!/usr/bin/env python3
# evaluate on test set and optionally save error analysis

import argparse
import csv
import os
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import classification_report as sk_classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from agnews_scratch.data import load_agnews_dataset
from agnews_scratch.metrics import compute_detailed_metrics, format_confusion_matrix
from agnews_scratch.utils import get_device, save_json, ensure_dir


def parse_args():
    parser = argparse.ArgumentParser(description="evaluate on test set")
    parser.add_argument("--model_dir", type=str, required=True, help="path to best/")
    parser.add_argument("--max_length", type=int, default=128, help="max seq length")
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--save_analysis", action="store_true", help="write analysis csvs")
    parser.add_argument("--max_misclassified", type=int, default=100, help="max misclassified rows")
    parser.add_argument("--max_low_confidence", type=int, default=100, help="max low conf rows")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.model_dir):
        raise ValueError(f"Model directory does not exist: {args.model_dir}")

    device = get_device()
    print("device:", device)

    print("model", args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    if getattr(model.config, "id2label", None):
        id2label: Dict[int, str] = {
            int(k): v for k, v in model.config.id2label.items()
        } if isinstance(model.config.id2label, dict) else {
            int(i): lbl for i, lbl in enumerate(model.config.id2label)
        }
    else:
        id2label = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
    label_names: List[str] = [id2label[i] for i in sorted(id2label)]

    print("dataset")
    _, test_dataset = load_agnews_dataset()

    texts = test_dataset["text"]
    true_labels = np.array(test_dataset["label"], dtype=int)
    indices = np.arange(len(true_labels), dtype=int)

    print("eval")
    all_predictions: List[int] = []
    all_labels: List[int] = []
    all_probs: List[List[float]] = []
    all_indices: List[int] = []

    with torch.no_grad():
        for start in range(0, len(texts), args.batch_size):
            end = start + args.batch_size
            batch_texts = texts[start:end]
            batch_labels = true_labels[start:end]
            batch_indices = indices[start:end]

            encodings = tokenizer(
                batch_texts,
                truncation=True,
                max_length=args.max_length,
                padding=True,
                return_tensors="pt",
            )
            encodings = {k: v.to(device) for k, v in encodings.items()}

            outputs = model(**encodings)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            all_predictions.extend(preds.cpu().tolist())
            all_labels.extend(batch_labels.tolist())
            all_probs.extend(probs.cpu().tolist())
            all_indices.extend(batch_indices.tolist())

    all_predictions = np.asarray(all_predictions, dtype=int)
    all_labels = np.asarray(all_labels, dtype=int)
    all_probs = np.asarray(all_probs, dtype=float)
    all_indices = np.asarray(all_indices, dtype=int)

    print("metrics")
    metrics = compute_detailed_metrics(all_predictions, all_labels, label_names=label_names)

    print()
    print("accuracy", f"{metrics['accuracy']:.4f}")
    print("macro_f1", f"{metrics['macro_f1']:.4f}")
    print("micro_f1", f"{metrics['micro_f1']:.4f}")
    for label_name, class_metrics in metrics["per_class"].items():
        print(label_name, "p", f"{class_metrics['precision']:.4f}", "r", f"{class_metrics['recall']:.4f}", "f1", f"{class_metrics['f1']:.4f}", "n", class_metrics["support"])
    print()
    print(format_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        label_names=label_names
    ))

    metrics_file = os.path.join(args.model_dir, "metrics_test.json")
    save_json(metrics, metrics_file)
    print("metrics file:", metrics_file)

    if args.save_analysis:
        analysis_dir = os.path.join(args.model_dir, "analysis")
        ensure_dir(analysis_dir)

        cm_counts = np.array(metrics["confusion_matrix"], dtype=int)
        cm_counts_path = os.path.join(analysis_dir, "confusion_matrix_counts.csv")
        with open(cm_counts_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["true/pred"] + label_names)
            for i, row in enumerate(cm_counts):
                writer.writerow([label_names[i]] + row.tolist())

        row_sums = cm_counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_normalized = cm_counts / row_sums
        cm_norm_path = os.path.join(analysis_dir, "confusion_matrix_normalized.csv")
        with open(cm_norm_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["# Row-normalized confusion matrix (rows sum to 1.0)"])
            writer.writerow(["true/pred"] + label_names)
            for i, row in enumerate(cm_normalized):
                writer.writerow([label_names[i]] + [f"{v:.6f}" for v in row.tolist()])

        class_report = metrics.get("classification_report")
        if class_report is None:
            class_report = sk_classification_report(
                all_labels,
                all_predictions,
                target_names=label_names,
                output_dict=True,
                zero_division=0,
            )
        class_report_path = os.path.join(analysis_dir, "classification_report.json")
        save_json(class_report, class_report_path)

        class_report_txt = sk_classification_report(
            all_labels,
            all_predictions,
            target_names=label_names,
            digits=4,
            zero_division=0,
        )
        class_report_txt_path = os.path.join(analysis_dir, "classification_report.txt")
        with open(class_report_txt_path, "w", encoding="utf-8") as f:
            f.write(class_report_txt)

        def _example_row(i: int) -> Dict[str, object]:
            true_id = int(all_labels[i])
            pred_id = int(all_predictions[i])
            probs_row = all_probs[i]
            confidence = float(probs_row[pred_id])
            true_name = id2label.get(true_id, str(true_id))
            pred_name = id2label.get(pred_id, str(pred_id))
            return {
                "index": int(all_indices[i]),
                "text": texts[all_indices[i]],
                "true_label_id": true_id,
                "true_label_name": true_name,
                "pred_label_id": pred_id,
                "pred_label_name": pred_name,
                "confidence": confidence,
                "prob_world": float(probs_row[0]) if len(probs_row) > 0 else 0.0,
                "prob_sports": float(probs_row[1]) if len(probs_row) > 1 else 0.0,
                "prob_business": float(probs_row[2]) if len(probs_row) > 2 else 0.0,
                "prob_sci_tech": float(probs_row[3]) if len(probs_row) > 3 else 0.0,
            }

        confidences = all_probs[np.arange(len(all_predictions)), all_predictions]
        mis_mask = all_predictions != all_labels
        mis_indices = np.where(mis_mask)[0]
        mis_sorted = mis_indices[np.argsort(confidences[mis_indices])[::-1]]
        mis_sorted = mis_sorted[: args.max_misclassified]

        if mis_sorted.size > 0:
            mis_csv_path = os.path.join(analysis_dir, "misclassified.csv")
            fieldnames = [
                "index", "text", "true_label_id", "true_label_name",
                "pred_label_id", "pred_label_name", "confidence",
                "prob_world", "prob_sports", "prob_business", "prob_sci_tech",
            ]
            with open(mis_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for i in mis_sorted:
                    writer.writerow(_example_row(int(i)))

        low_sorted = np.argsort(confidences)[: args.max_low_confidence]
        if low_sorted.size > 0:
            low_csv_path = os.path.join(analysis_dir, "low_confidence.csv")
            fieldnames = [
                "index", "text", "true_label_id", "true_label_name",
                "pred_label_id", "pred_label_name", "confidence",
                "prob_world", "prob_sports", "prob_business", "prob_sci_tech",
            ]
            with open(low_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for i in low_sorted:
                    writer.writerow(_example_row(int(i)))

        print("analysis:", analysis_dir)


if __name__ == "__main__":
    main()
