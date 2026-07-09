"""LIME image explainability with superpixel-based batch exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from explainability.visualization import save_publication_heatmap, save_rgb_image


def tensor_to_lime_image(image: torch.Tensor) -> np.ndarray:
    image = image.detach().cpu().permute(1, 2, 0).numpy()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image = (image * std) + mean
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).astype(np.uint8)


def segment_superpixels(image: np.ndarray, *, n_segments: int = 50, compactness: float = 10.0, sigma: float = 1.0) -> np.ndarray | None:
    try:
        from skimage.segmentation import slic
    except ImportError:
        return None
    return slic(
        image,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        start_label=0,
    ).astype(np.int32)


def _predict_fn(model: nn.Module, device: str):
    def _predict(batch: np.ndarray) -> np.ndarray:
        tensors = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=tensors.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=tensors.device).view(1, 3, 1, 1)
        tensors = (tensors.to(device) - mean) / std
        with torch.no_grad():
            logits = model(tensors)
            probs = torch.softmax(logits, dim=1)
        return probs.detach().cpu().numpy()

    return _predict


def compute_lime_explanation(
    model: nn.Module,
    image: torch.Tensor,
    device: str,
    num_samples: int = 500,
) -> dict[str, Any] | None:
    try:
        from lime import lime_image
    except ImportError:
        return None

    model.eval()
    explainer = lime_image.LimeImageExplainer()
    img = tensor_to_lime_image(image)
    predict_fn = _predict_fn(model, device)
    explanation = explainer.explain_instance(img, predict_fn, top_labels=2, num_samples=num_samples)
    return {"explanation": explanation, "top_labels": explanation.top_labels, "image": img}


def build_superpixel_masks(
    explanation: Any,
    label: int,
    *,
    num_features: int = 10,
    hide_rest: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    segments = explanation.segments
    local_exp = dict(explanation.local_exp[label])
    positive_ids = [seg_id for seg_id, weight in local_exp.items() if weight > 0]
    negative_ids = [seg_id for seg_id, weight in local_exp.items() if weight < 0]

    pos_sorted = sorted(positive_ids, key=lambda seg_id: local_exp[seg_id], reverse=True)[:num_features]
    neg_sorted = sorted(negative_ids, key=lambda seg_id: local_exp[seg_id])[:num_features]

    positive_mask = np.isin(segments, pos_sorted).astype(np.uint8)
    negative_mask = np.isin(segments, neg_sorted).astype(np.uint8)
    combined = np.zeros_like(segments, dtype=np.int8)
    combined[positive_mask.astype(bool)] = 1
    combined[negative_mask.astype(bool)] = -1
    return positive_mask, negative_mask, combined


def create_visual_overlay(image: np.ndarray, positive_mask: np.ndarray, negative_mask: np.ndarray) -> np.ndarray:
    overlay = image.copy().astype(np.float32)
    overlay[positive_mask.astype(bool)] = 0.65 * overlay[positive_mask.astype(bool)] + 0.35 * np.array([0, 255, 0])
    overlay[negative_mask.astype(bool)] = 0.65 * overlay[negative_mask.astype(bool)] + 0.35 * np.array([255, 0, 0])
    return np.clip(overlay, 0, 255).astype(np.uint8)


def _save_mask(mask: np.ndarray, path: Path) -> None:
    save_rgb_image(mask.astype(np.uint8) * 255, path)


def run_lime_analysis(
    model: nn.Module,
    loader,
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    output_dir: str | Path,
    device: str,
) -> dict[str, Any]:
    lime_cfg = cfg.get("lime", cfg.get("explainability", {}).get("lime", {}))
    if not lime_cfg.get("enabled", True):
        return {}

    output_dir = Path(output_dir) / lime_cfg.get("output_dir", "lime")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_images: list[torch.Tensor] = []
    for batch in loader:
        all_images.append(batch["image"])
    if not all_images:
        return {}
    images = torch.cat(all_images, dim=0)

    metadata = pd.DataFrame(records).copy()
    metadata["correct"] = metadata["label"] == metadata["y_pred"]
    max_samples = int(lime_cfg.get("max_samples_per_group", 32))
    num_samples = int(lime_cfg.get("num_samples", 500))
    num_features = int(lime_cfg.get("num_features", 10))

    summary: dict[str, Any] = {}
    groups = {
        "correct": metadata[metadata["correct"]].head(max_samples).copy(),
        "incorrect": metadata[~metadata["correct"]].head(max_samples).copy(),
    }

    for group_name, group_df in groups.items():
        group_dir = output_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        if group_df.empty:
            summary[group_name] = {"n_samples": 0}
            continue

        rows: list[dict[str, Any]] = []
        positive_maps: list[np.ndarray] = []
        negative_maps: list[np.ndarray] = []

        for _, row in group_df.iterrows():
            idx = int(row.name)
            explanation_data = compute_lime_explanation(model, images[idx], device=device, num_samples=num_samples)
            if explanation_data is None:
                return {"warning": "lime package is not installed"}
            explanation = explanation_data["explanation"]
            image = explanation_data["image"]
            target_label = int(row["y_pred"])
            positive_mask, negative_mask, combined = build_superpixel_masks(
                explanation,
                target_label,
                num_features=num_features,
                hide_rest=bool(lime_cfg.get("hide_rest", False)),
            )

            sample_dir = group_dir / "samples" / str(int(row["sample_id"]))
            sample_dir.mkdir(parents=True, exist_ok=True)
            overlay = create_visual_overlay(image, positive_mask, negative_mask)
            _save_mask(positive_mask, sample_dir / "positive_superpixels.png")
            _save_mask(negative_mask, sample_dir / "negative_superpixels.png")
            save_rgb_image(overlay, sample_dir / "visual_overlay.png")
            np.save(sample_dir / "positive_superpixels.npy", positive_mask.astype(np.uint8))
            np.save(sample_dir / "negative_superpixels.npy", negative_mask.astype(np.uint8))
            np.save(sample_dir / "combined_superpixels.npy", combined.astype(np.int8))

            positive_maps.append(positive_mask.astype(np.float32))
            negative_maps.append(negative_mask.astype(np.float32))
            rows.append(
                {
                    "sample_id": int(row["sample_id"]),
                    "label": int(row["label"]),
                    "y_pred": int(row["y_pred"]),
                    "positive_superpixels_path": str(sample_dir / "positive_superpixels.npy"),
                    "negative_superpixels_path": str(sample_dir / "negative_superpixels.npy"),
                    "visual_overlay_path": str(sample_dir / "visual_overlay.png"),
                }
            )

        records_df = pd.DataFrame(rows)
        records_df.to_csv(group_dir / "lime_records.csv", index=False)
        pos_avg = np.mean(np.stack(positive_maps), axis=0)
        neg_avg = np.mean(np.stack(negative_maps), axis=0)
        np.save(group_dir / "positive_superpixels_average.npy", pos_avg.astype(np.float32))
        np.save(group_dir / "negative_superpixels_average.npy", neg_avg.astype(np.float32))
        save_publication_heatmap(pos_avg, group_dir / "positive_summary_figure.png", title=f"LIME Positive: {group_name}")
        save_publication_heatmap(neg_avg, group_dir / "negative_summary_figure.png", title=f"LIME Negative: {group_name}")

        summary[group_name] = {
            "n_samples": int(len(records_df)),
            "records_path": str(group_dir / "lime_records.csv"),
            "positive_average_path": str(group_dir / "positive_superpixels_average.npy"),
            "negative_average_path": str(group_dir / "negative_superpixels_average.npy"),
            "positive_summary_figure": str(group_dir / "positive_summary_figure.png"),
            "negative_summary_figure": str(group_dir / "negative_summary_figure.png"),
        }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
