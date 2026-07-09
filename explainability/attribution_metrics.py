"""Quantitative spatial attribution metrics (IoU_face, FBAR, etc.)."""

from __future__ import annotations

from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from datasets.mtcnn_masks import load_mask


def _top_attention_mask(attr_map: np.ndarray, top_percentile: float = 0.30) -> np.ndarray:
    flat = attr_map.ravel()
    threshold = np.quantile(flat, 1.0 - top_percentile)
    return (attr_map >= threshold).astype(np.float32)


def compute_iou_face(attr_map: np.ndarray, face_mask: np.ndarray, top_percentile: float = 0.30) -> float:
    a_top = _top_attention_mask(attr_map, top_percentile)
    intersection = (a_top * face_mask).sum()
    union = ((a_top + face_mask) > 0).sum()
    return float(intersection / max(union, 1))


def compute_fbar(attr_map: np.ndarray, face_mask: np.ndarray) -> float:
    face_sum = (attr_map * face_mask).sum()
    bg_sum = (attr_map * (1.0 - face_mask)).sum()
    return float(face_sum / max(bg_sum, 1e-8))


def compute_spatial_metrics(
    attr_map: np.ndarray,
    face_mask: np.ndarray | None,
    top_percentile: float = 0.30,
    fbar_threshold: float = 1.5,
) -> dict[str, Any]:
    attr_map = np.maximum(attr_map.astype(np.float64), 0)
    if attr_map.sum() > 0:
        attr_map = attr_map / attr_map.sum()

    if face_mask is None:
        h, w = attr_map.shape
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w // 2, h // 2
        face_mask = (((xx - cx) ** 2 / (0.22 * w) ** 2 + (yy - cy) ** 2 / (0.28 * h) ** 2) <= 1).astype(np.float32)

    fbar = compute_fbar(attr_map, face_mask)
    iou = compute_iou_face(attr_map, face_mask, top_percentile)
    face_mass = float((attr_map * face_mask).sum())
    bg_mass = float((attr_map * (1.0 - face_mask)).sum())
    outside = _top_attention_mask(attr_map, top_percentile) * (1.0 - face_mask)
    entropy = float(-(attr_map * np.log(attr_map + 1e-12)).sum())
    ys, xs = np.where(attr_map > 0)
    cy, cx = float(np.mean(ys)), float(np.mean(xs))
    h, w = attr_map.shape
    centroid_offset = float(np.sqrt(((cy - h / 2) / h) ** 2 + ((cx - w / 2) / w) ** 2))

    thresholds = {}
    for p in (90, 95, 99):
        t = np.quantile(attr_map, p / 100.0)
        thresholds[f"threshold_coverage.p{p}"] = float((attr_map >= t).mean())

    return {
        "iou_face": iou,
        "fbar": fbar,
        "background_dependency": fbar < fbar_threshold,
        "face_mass_ratio": face_mass,
        "background_mass_ratio": bg_mass,
        "high_activation_outside_face": float(outside.sum() / max(outside.size, 1)),
        "attribution_entropy": entropy,
        "centroid_offset": centroid_offset,
        **thresholds,
    }


def analyze_sample(
    attr_map: np.ndarray,
    record: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    metric_cfg = cfg.get("attribution_metrics", {})
    top_p = float(metric_cfg.get("top_percentile", 0.30))
    fbar_t = float(metric_cfg.get("fbar_threshold", 1.5))
    mask = load_mask(record.get("mask_path"), shape=attr_map.shape)
    metrics = compute_spatial_metrics(attr_map, mask, top_percentile=top_p, fbar_threshold=fbar_t)
    return {
        **metrics,
        "race": record.get("race"),
        "gender": record.get("gender"),
        "label": record.get("label"),
        "y_pred": record.get("y_pred"),
        "sample_id": record.get("sample_id"),
    }


def aggregate_by_demographic_group(
    metrics_df: pd.DataFrame,
    group_columns: list[str] | tuple[str, ...] = ("race",),
) -> pd.DataFrame:
    metric_cols = [
        "iou_face",
        "fbar",
        "face_mass_ratio",
        "background_mass_ratio",
        "high_activation_outside_face",
        "attribution_entropy",
        "centroid_offset",
    ]
    present_metric_cols = [col for col in metric_cols if col in metrics_df.columns]
    grouped = (
        metrics_df.groupby(list(group_columns))
        .agg({**{col: ["mean", "std"] for col in present_metric_cols}, "sample_id": "count"})
        .reset_index()
    )
    grouped.columns = [
        "_".join(str(part) for part in col if part).rstrip("_") if isinstance(col, tuple) else str(col)
        for col in grouped.columns
    ]
    return grouped.rename(columns={"sample_id_count": "n_samples"})


def build_statistical_report(
    metrics_df: pd.DataFrame,
    ac_report: dict[str, Any],
    group_columns: list[str] | tuple[str, ...] = ("race",),
) -> dict[str, Any]:
    overall = {
        "n_samples": int(len(metrics_df)),
        "iou_face_mean": float(metrics_df["iou_face"].mean()) if "iou_face" in metrics_df else float("nan"),
        "fbar_mean": float(metrics_df["fbar"].mean()) if "fbar" in metrics_df else float("nan"),
        "attention_consistency": float(ac_report.get("AC", float("nan"))),
    }
    group_summary = aggregate_by_demographic_group(metrics_df, group_columns)
    disparity = {
        "iou_face_range": float(group_summary["iou_face_mean"].max() - group_summary["iou_face_mean"].min())
        if "iou_face_mean" in group_summary and not group_summary.empty
        else float("nan"),
        "fbar_range": float(group_summary["fbar_mean"].max() - group_summary["fbar_mean"].min())
        if "fbar_mean" in group_summary and not group_summary.empty
        else float("nan"),
    }
    return {
        "overall": overall,
        "group_summary": group_summary.to_dict(orient="records"),
        "disparity": disparity,
        "attention_consistency": ac_report,
    }


def save_distribution_plots(
    metrics_df: pd.DataFrame,
    output_dir: str,
    group_col: str = "race",
) -> list[str]:
    output = []
    for metric in ("iou_face", "fbar", "attribution_entropy", "centroid_offset"):
        if metric not in metrics_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=metrics_df, x=group_col, y=metric, ax=ax)
        ax.set_title(f"{metric} by {group_col}")
        ax.set_xlabel(group_col)
        ax.set_ylabel(metric)
        fig.tight_layout()
        path = f"{output_dir}/{metric}_by_{group_col}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        output.append(path)
    return output
