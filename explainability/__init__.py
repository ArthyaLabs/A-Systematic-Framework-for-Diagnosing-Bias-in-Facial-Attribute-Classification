"""Explainability pipeline orchestration."""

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
from evaluation.fairness_metrics import (
    build_bias_detection_report,
    build_bias_detection_table,
    evaluate_decision_rules,
)
from explainability.attention_consistency import compute_attention_consistency
from explainability.attribution_metrics import (
    aggregate_by_demographic_group,
    analyze_sample,
    build_statistical_report,
    save_distribution_plots,
)
from explainability.gradcam_analysis import compute_gradcam_maps, normalize_map, save_gradcam_artifacts
from explainability.lime_analysis import run_lime_analysis
from explainability.shap_analysis import run_shap_analysis


def run_explainability(
    model: nn.Module,
    loader: DataLoader,
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    architecture: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    device = resolve_device(cfg.get("device", "auto"))
    model = model.to(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_maps: list[np.ndarray] = []
    all_records: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    raw_images: list[torch.Tensor] = []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"]
        maps = compute_gradcam_maps(model, images, targets=labels.to(device))
        batch_records = []
        for i in range(len(labels)):
            rec = {
                "race": int(batch["race"][i]),
                "gender": int(batch["gender"][i]),
                "label": int(batch["label"][i]),
                "y_pred": int(batch.get("y_pred", labels)[i]) if "y_pred" in batch else int(labels[i]),
                "mask_path": batch.get("mask_path", [None] * len(labels))[i]
                if isinstance(batch.get("mask_path"), list)
                else batch.get("mask_path"),
                "sample_id": int(batch.get("sample_id", torch.tensor([0]))[i]),
            }
            batch_records.append(rec)
            raw_images.append(batch["image"][i].detach().cpu())

        for i, attr_map in enumerate(maps):
            norm_map = normalize_map(attr_map)
            all_maps.append(norm_map)
            all_records.append(batch_records[i])
            metric_rows.append(analyze_sample(norm_map, batch_records[i], cfg.get("explainability", cfg)))

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(output_dir / "attribution_metrics.csv", index=False)

    ac_cfg = cfg.get("attention_consistency", cfg.get("explainability", {}).get("attention_consistency", {}))
    ac_report = compute_attention_consistency(
        all_maps,
        all_records,
        match_on=ac_cfg.get("match_on", "label"),
        sensitive_attribute=ac_cfg.get("sensitive_attribute", "race"),
    )
    with open(output_dir / "attention_consistency.json", "w", encoding="utf-8") as f:
        json.dump(ac_report, f, indent=2)

    attr_group_df = metrics_df.groupby("race").agg(
        mean_iou_face=("iou_face", "mean"),
        mean_fbar=("fbar", "mean"),
        n=("iou_face", "count"),
    ).reset_index()
    attr_group_df.to_csv(output_dir / "demographic_group_attribution_summary.csv", index=False)

    statistical_report = build_statistical_report(metrics_df, ac_report, group_columns=("race",))
    with open(output_dir / "quantitative_attribution_report.json", "w", encoding="utf-8") as f:
        json.dump(statistical_report, f, indent=2)
    aggregate_by_demographic_group(metrics_df, ("race", "gender")).to_csv(
        output_dir / "demographic_joint_group_attribution_summary.csv", index=False
    )
    distribution_plot_dir = output_dir / "distribution_figures"
    distribution_plot_dir.mkdir(parents=True, exist_ok=True)
    distribution_plots = save_distribution_plots(metrics_df, str(distribution_plot_dir), group_col="race")

    bias_report = evaluate_decision_rules(
        metric_rows,
        attr_group_df,
        ac_report,
        cfg.get("explainability", cfg),
    )
    with open(output_dir / "bias_anomalies.json", "w", encoding="utf-8") as f:
        json.dump(bias_report, f, indent=2)
    bias_detection_table = build_bias_detection_table(attr_group_df, ac_report, cfg.get("explainability", cfg))
    bias_detection_table.to_csv(output_dir / "bias_detection_report.csv", index=False)
    bias_detection_report = build_bias_detection_report(attr_group_df, ac_report, cfg.get("explainability", cfg))
    with open(output_dir / "bias_detection_report.json", "w", encoding="utf-8") as f:
        json.dump(bias_detection_report, f, indent=2)

    gradcam_artifacts = save_gradcam_artifacts(
        torch.stack(raw_images),
        np.stack(all_maps).astype(np.float32),
        all_records,
        cfg,
        output_dir,
    )
    shap_summary = run_shap_analysis(model, loader, all_records, cfg, output_dir, device)
    lime_summary = run_lime_analysis(model, loader, all_records, cfg, output_dir, device)

    return {
        "metrics_df": metrics_df,
        "ac_report": ac_report,
        "bias_report": bias_report,
        "bias_detection_report": bias_detection_report,
        "bias_detection_table": bias_detection_table,
        "gradcam_artifacts": gradcam_artifacts,
        "lime_summary": lime_summary,
        "shap_summary": shap_summary,
        "group_summary": attr_group_df,
        "statistical_report": statistical_report,
        "distribution_plots": distribution_plots,
        "maps": all_maps,
        "records": all_records,
    }
