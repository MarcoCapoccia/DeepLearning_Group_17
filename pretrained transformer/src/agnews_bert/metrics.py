# accuracy macro f1 confusion matrix
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_metrics(
    predictions: np.ndarray, labels: np.ndarray, label_names: List[str]
) -> Dict[str, float]:
    # accuracy macro f1 and per class from sklearn report
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")
    report = classification_report(
        labels, predictions, target_names=label_names, output_dict=True
    )
    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
    }
    for idx, label_name in enumerate(label_names):
        metrics[f"{label_name.lower()}_precision"] = float(
            report[label_name]["precision"]
        )
        metrics[f"{label_name.lower()}_recall"] = float(report[label_name]["recall"])
        metrics[f"{label_name.lower()}_f1"] = float(report[label_name]["f1-score"])
    return metrics


def get_confusion_matrix(
    predictions: np.ndarray, labels: np.ndarray, label_names: List[str]
) -> Tuple[np.ndarray, List[str]]:
    # sklearn confusion matrix
    cm = confusion_matrix(labels, predictions)
    return cm, label_names


def print_confusion_matrix(cm: np.ndarray, label_names: List[str]) -> None:
    print("\nconfusion matrix:")
    print(" " * 12, end="")
    for name in label_names:
        print(f"{name:>12}", end="")
    print()
    for i, name in enumerate(label_names):
        print(f"{name:>12}", end="")
        for j in range(len(label_names)):
            print(f"{cm[i, j]:>12}", end="")
        print()
