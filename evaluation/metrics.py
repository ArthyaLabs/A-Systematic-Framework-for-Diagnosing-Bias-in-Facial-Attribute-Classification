"""Standard classification metrics and export utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        try:
            positive_scores = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            metrics["roc_auc"] = float(roc_auc_score(y_true, positive_scores))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: dict[int, str] | None = None,
) -> pd.DataFrame:
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    rows = []
    for label, p, r, f, s in zip(labels, precision, recall, f1, support):
        rows.append(
            {
                "class_id": int(label),
                "class_name": class_names.get(int(label), str(label)) if class_names else str(label),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
        )
    return pd.DataFrame(rows)


def build_metrics_table(
    dataset: str,
    architecture: str,
    metrics: dict[str, float],
) -> pd.DataFrame:
    ordered = [
        ("Accuracy", metrics.get("accuracy")),
        ("Precision", metrics.get("precision")),
        ("Recall", metrics.get("recall")),
        ("Macro F1", metrics.get("macro_f1")),
        ("ROC AUC", metrics.get("roc_auc")),
    ]
    return pd.DataFrame(
        [
            {
                "dataset": dataset,
                "architecture": architecture,
                "metric": name,
                "value": float(value) if value is not None else float("nan"),
            }
            for name, value in ordered
        ]
    )


def build_publication_table(
    dataset: str,
    architecture: str,
    metrics: dict[str, float],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Dataset": dataset,
                "Architecture": architecture,
                "Accuracy": round(float(metrics.get("accuracy", float("nan"))), 4),
                "Precision": round(float(metrics.get("precision", float("nan"))), 4),
                "Recall": round(float(metrics.get("recall", float("nan"))), 4),
                "Macro F1": round(float(metrics.get("macro_f1", float("nan"))), 4),
                "ROC AUC": round(float(metrics.get("roc_auc", float("nan"))), 4),
            }
        ]
    )


def publication_markdown_table(table: pd.DataFrame) -> str:
    headers = list(table.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines) + "\n"
