"""End-to-end evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs import resolve_device
from evaluation.confusion import compute_confusion, confusion_to_dataframe
from evaluation.fairness_metrics import (
    build_fairness_summary,
    build_fairness_tables,
    group_predictions_table,
)
from evaluation.metrics import (
    build_metrics_table,
    build_publication_table,
    compute_classification_metrics,
    compute_per_class_metrics,
    publication_markdown_table,
)


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict[str, Any]]]:
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    demographics: dict[str, list] = {"race": [], "gender": []}
    records: list[dict[str, Any]] = []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())
        demographics["race"].extend(batch["race"].cpu().numpy().tolist())
        demographics["gender"].extend(batch["gender"].cpu().numpy().tolist())
        for i in range(len(labels)):
            records.append(
                {
                    "race": int(batch["race"][i]),
                    "gender": int(batch["gender"][i]),
                    "label": int(batch["label"][i]),
                    "y_pred": int(preds[i]),
                    "image_path": batch.get("image_path", [""] * len(labels))[i]
                    if isinstance(batch.get("image_path"), list)
                    else batch["image_path"][i],
                    "mask_path": batch.get("mask_path", [None] * len(labels))[i]
                    if isinstance(batch.get("mask_path"), list)
                    else batch.get("mask_path"),
                    "sample_id": int(batch.get("sample_id", torch.tensor([0]))[i]),
                }
            )

    demo_arrays = {k: np.array(v) for k, v in demographics.items()}
    return (
        np.array(y_true),
        np.array(y_pred),
        np.array(y_prob),
        demo_arrays,
        records,
    )


def run_evaluation(
    model: nn.Module,
    loader: DataLoader,
    cfg: dict[str, Any],
    dataset: str,
    architecture: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    device = resolve_device(cfg.get("device", "auto"))
    model = model.to(device)
    y_true, y_pred, y_prob, demographics, records = collect_predictions(model, loader, device)
    table = group_predictions_table(y_true, y_pred, y_prob, demographics)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "predictions.csv", index=False)

    classification = compute_classification_metrics(y_true, y_pred, y_prob)
    metrics_table = build_metrics_table(dataset, architecture, classification)
    metrics_table.to_csv(output_dir / "metrics.csv", index=False)

    per_class_metrics = compute_per_class_metrics(
        y_true,
        y_pred,
        class_names={0: "female", 1: "male"},
    )
    per_class_metrics.to_csv(output_dir / "per_class_metrics.csv", index=False)

    fairness_cfg = cfg.get("fairness", {})
    sensitive = fairness_cfg.get("sensitive_attributes", ["race"])
    positive_class = int(fairness_cfg.get("positive_class", 1))
    summary = build_fairness_summary(dataset, architecture, table, sensitive)
    with open(output_dir / "fairness_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    fairness_tables = build_fairness_tables(table, sensitive, positive_class=positive_class)
    fairness_tables["fairness_summary_table"].to_csv(output_dir / "fairness_metrics_summary.csv", index=False)
    fairness_tables["subgroup_accuracy_table"].to_csv(output_dir / "subgroup_accuracy.csv", index=False)
    fairness_tables["protected_confusions_table"].to_csv(output_dir / "protected_confusions.csv", index=False)
    fairness_tables["largest_disparities_table"].to_csv(output_dir / "largest_disparities.csv", index=False)

    confusion = compute_confusion(y_true, y_pred)
    np.save(output_dir / "confusion.npy", confusion)
    confusion_df = confusion_to_dataframe(confusion, class_names=("female", "male"))
    confusion_df.to_csv(output_dir / "confusion_matrix.csv")

    publication_table = build_publication_table(dataset, architecture, classification)
    publication_table.to_csv(output_dir / "publication_metrics_table.csv", index=False)
    (output_dir / "publication_metrics_table.md").write_text(
        publication_markdown_table(publication_table),
        encoding="utf-8",
    )

    return {
        "summary": summary,
        "classification": classification,
        "metrics_table": metrics_table,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": confusion_df,
        "publication_table": publication_table,
        "fairness_tables": fairness_tables,
        "records": records,
        "table": table,
    }
