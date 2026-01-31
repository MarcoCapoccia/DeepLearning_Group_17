# accuracy f1 confusion matrix helpers

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray
) -> Dict[str, float]:
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")
    micro_f1 = f1_score(labels, predictions, average="micro")

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
    }


def compute_detailed_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    label_names: List[str] = None
) -> Dict:
    if label_names is None:
        label_names = ["World", "Sports", "Business", "Sci/Tech"]

    metrics = compute_metrics(predictions, labels)

    report = classification_report(
        labels,
        predictions,
        target_names=label_names,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(labels, predictions)

    per_class_metrics = {}
    for i, label_name in enumerate(label_names):
        per_class_metrics[label_name] = {
            "precision": float(report[label_name]["precision"]),
            "recall": float(report[label_name]["recall"]),
            "f1": float(report[label_name]["f1-score"]),
            "support": int(report[label_name]["support"]),
        }

    metrics["per_class"] = per_class_metrics
    metrics["confusion_matrix"] = cm.tolist()
    metrics["classification_report"] = report
    if "macro avg" in report:
        metrics["macro_avg"] = {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1": float(report["macro avg"]["f1-score"]),
            "support": int(report["macro avg"]["support"]),
        }
    if "weighted avg" in report:
        metrics["weighted_avg"] = {
            "precision": float(report["weighted avg"]["precision"]),
            "recall": float(report["weighted avg"]["recall"]),
            "f1": float(report["weighted avg"]["f1-score"]),
            "support": int(report["weighted avg"]["support"]),
        }

    return metrics


def format_confusion_matrix(
    cm: np.ndarray,
    label_names: List[str] = None
) -> str:
    if label_names is None:
        label_names = ["World", "Sports", "Business", "Sci/Tech"]

    n = len(label_names)
    lines = ["Confusion Matrix:"]
    lines.append(" " * 12 + " ".join(f"{name:>10}" for name in label_names))

    for i in range(n):
        line = f"{label_names[i]:>10} " + " ".join(f"{cm[i][j]:>10}" for j in range(n))
        lines.append(line)

    return "\n".join(lines)
