"""Grad-CAM attribution utilities with artifact export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from captum.attr import LayerGradCam

from explainability.visualization import overlay_heatmap, save_publication_heatmap, save_rgb_image


def _last_conv_candidates(model: nn.Module) -> list[tuple[str, nn.Module]]:
    candidates: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            candidates.append((name, module))
    return candidates


def locate_final_convolution_layer(model: nn.Module) -> nn.Module:
    candidates = _last_conv_candidates(model)
    if candidates:
        return candidates[-1][1]
    if hasattr(model, "features"):
        features = getattr(model, "features")
        for module in reversed(list(features.modules())):
            if isinstance(module, nn.Conv2d):
                return module
    raise ValueError("Could not automatically locate a final convolution layer for GradCAM.")


def compute_gradcam_maps(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor | None = None,
    target_layer: nn.Module | None = None,
) -> np.ndarray:
    model.eval()
    if target_layer is None:
        target_layer = locate_final_convolution_layer(model)
    cam = LayerGradCam(model, target_layer)
    if targets is None:
        logits = model(images)
        targets = logits.argmax(dim=1)
    attrs = cam.attribute(images, target=targets)
    maps = attrs.detach().cpu().numpy()
    if maps.ndim == 4:
        maps = maps[:, 0, :, :]
    if maps.ndim == 2:
        maps = maps[None, ...]
    resized = []
    h, w = images.shape[-2:]
    for attr_map in maps:
        resized.append(cv2.resize(attr_map, (w, h), interpolation=cv2.INTER_LINEAR))
    return np.stack(resized).astype(np.float32)


def normalize_map(attr_map: np.ndarray) -> np.ndarray:
    attr_map = np.maximum(attr_map, 0)
    if float(attr_map.max()) <= 0:
        return attr_map.astype(np.float32)
    attr_map = attr_map - attr_map.min()
    denom = attr_map.max()
    if denom <= 0:
        return attr_map.astype(np.float32)
    return (attr_map / denom).astype(np.float32)


def threshold_top_attention(attr_map: np.ndarray, percentile: float = 0.70) -> np.ndarray:
    threshold = float(np.quantile(attr_map, percentile))
    return (attr_map >= threshold).astype(np.uint8)


def tensor_to_rgb_image(image: torch.Tensor) -> np.ndarray:
    image = image.detach().cpu().permute(1, 2, 0).numpy()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image = (image * std) + mean
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).astype(np.uint8)


def save_gradcam_artifacts(
    images: torch.Tensor,
    gradcam_maps: np.ndarray,
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    output_dir: str | Path,
) -> pd.DataFrame:
    import pandas as pd

    gradcam_cfg = cfg.get("gradcam", cfg.get("explainability", {}).get("gradcam", {}))
    viz_cfg = cfg.get("visualization", cfg.get("explainability", {}).get("visualization", {}))
    output_dir = Path(output_dir) / gradcam_cfg.get("output_dir", "gradcam")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for i, (image_tensor, raw_map, record) in enumerate(zip(images, gradcam_maps, records)):
        sample_id = int(record.get("sample_id", i))
        sample_dir = output_dir / "samples" / str(sample_id)
        sample_dir.mkdir(parents=True, exist_ok=True)

        norm_map = normalize_map(raw_map)
        thresholded = threshold_top_attention(norm_map, percentile=0.70)
        rgb_image = tensor_to_rgb_image(image_tensor)

        raw_path = sample_dir / "attention_raw.npy"
        norm_path = sample_dir / "attention_normalized.npy"
        threshold_path = sample_dir / "attention_top30_mask.npy"
        heatmap_path = sample_dir / "heatmap.png"
        overlay_path = sample_dir / "overlay.png"
        publication_path = sample_dir / "publication_heatmap.png"
        image_path = sample_dir / "input_image.png"

        np.save(raw_path, raw_map.astype(np.float32))
        np.save(norm_path, norm_map.astype(np.float32))
        np.save(threshold_path, thresholded.astype(np.uint8))
        save_rgb_image(rgb_image, image_path)
        save_publication_heatmap(norm_map, publication_path, title=f"GradCAM {sample_id}")
        save_publication_heatmap(thresholded.astype(np.float32), heatmap_path, title=f"Top 30% Attention {sample_id}", cmap="jet")
        overlay_heatmap(
            rgb_image,
            norm_map,
            overlay_path,
            alpha=float(viz_cfg.get("alpha", 0.5)),
            cmap=str(viz_cfg.get("cmap", "jet")),
        )

        rows.append(
            {
                "sample_id": sample_id,
                "label": int(record.get("label", -1)),
                "y_pred": int(record.get("y_pred", -1)),
                "heatmap_path": str(heatmap_path),
                "overlay_path": str(overlay_path),
                "raw_attention_path": str(raw_path),
                "normalized_attention_path": str(norm_path),
                "threshold_mask_path": str(threshold_path),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "gradcam_artifacts.csv", index=False)
    summary = {
        "n_samples": int(len(df)),
        "top_attention_percent": 30,
        "threshold_percentile": 70,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return df
