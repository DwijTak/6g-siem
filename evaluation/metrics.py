from typing import Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

CLASSES = ["CLEAN", "BARRAGE", "PILOT", "NARROWBAND"]


def compute_binary_metrics(
    y_true: list[str],
    y_pred: list[str],
    latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Compute binary intrusion detection metrics: NORMAL (0) vs INTRUSION DETECTED (1)."""
    yt = np.array([0 if label == "CLEAN" else 1 for label in y_true])
    yp = np.array([0 if label == "CLEAN" else 1 for label in y_pred])

    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "fpr": float(fpr),
        "avg_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    }


def compute_multiclass_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str] = CLASSES,
) -> dict[str, Any]:
    """Compute multiclass accuracy, per-class report, macro/weighted averages, and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "report": report,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }
