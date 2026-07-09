"""SHAP-based feature attribution utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from explainability.visualization import save_publication_heatmap


def _to_numpy_maps(shap_values: Any) -> np.ndarray:
    if isinstance(shap_values, list):
        values = np.asarray(shap_values[-1])
    else:
        values = np.asarray(shap_values)
    if values.ndim == 5:
        values = np.abs(values).mean(axis=1)
    elif values.ndim == 4:
        values = np.abs(values).mean(axis=1)
    return values


def compute_shap_values(
    model: nn.Module,
    images: torch.Tensor,
    background: torch.Tensor | None = None,
    n_samples: int = 50,
) -> np.ndarray | None:
    try:
        import shap
    except ImportError:
        return None

    model.eval()
    if background is None:
        background = images[: min(4, len(images))]
    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(images, nsamples=n_samples)
    return _to_numpy_maps(shap_values)


def aggregate_attribution_maps(attribution_maps: np.ndarray) -> np.ndarray:
    if attribution_maps.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    return attribution_maps.mean(axis=0).astype(np.float32)


def _save_group_arrays(
    group_dir: Path,
    shap_maps: np.ndarray,
    metadata: pd.DataFrame,
) -> None:
    group_dir.mkdir(parents=True, exist_ok=True)
    np.save(group_dir / "raw_values.npy", shap_maps.astype(np.float32))
    np.save(group_dir / "average_attribution_map.npy", aggregate_attribution_maps(shap_maps))
    metadata.to_csv(group_dir / "raw_values.csv", index=False)


def _save_group_figures(
    group_dir: Path,
    shap_maps: np.ndarray,
    name: str,
) -> None:
    avg_map = aggregate_attribution_maps(shap_maps)
    if avg_map.size == 0:
        return
    save_publication_heatmap(avg_map, group_dir / "publication_average_heatmap.png", title=f"SHAP Average: {name}")
    save_publication_heatmap(avg_map, group_dir / "average_heatmap.png", title=f"SHAP Heatmap: {name}", cmap="jet")


def run_shap_analysis(
    model: nn.Module,
    loader,
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    output_dir: str | Path,
    device: str,
) -> dict[str, Any]:
    shap_cfg = cfg.get("shap", cfg.get("explainability", {}).get("shap", {}))
    if not shap_cfg.get("enabled", True):
        return {}

    output_dir = Path(output_dir) / shap_cfg.get("output_dir", "shap")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_images: list[torch.Tensor] = []
    for batch in loader:
        all_images.append(batch["image"])
    if not all_images:
        return {}
    images = torch.cat(all_images, dim=0)
    background = images[: min(int(shap_cfg.get("background_size", 8)), len(images))].to(device)

    metadata = pd.DataFrame(records).copy()
    metadata["correct"] = metadata["label"] == metadata["y_pred"]
    max_samples = int(shap_cfg.get("max_samples_per_group", 32))
    nsamples = int(shap_cfg.get("nsamples", 50))

    result_summary: dict[str, Any] = {}
    group_frames: dict[str, pd.DataFrame] = {
        "correct": metadata[metadata["correct"]].head(max_samples).copy(),
        "incorrect": metadata[~metadata["correct"]].head(max_samples).copy(),
    }

    for group_name, group_df in group_frames.items():
        group_dir = output_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        if group_df.empty:
            result_summary[group_name] = {"n_samples": 0}
            continue

        idxs = group_df.index.to_list()
        group_images = images[idxs].to(device)
        shap_maps = compute_shap_values(model, group_images, background=background, n_samples=nsamples)
        if shap_maps is None:
            return {"warning": "shap package is not installed"}

        group_df = group_df.reset_index(drop=True)
        group_df["raw_values_path"] = str(group_dir / "raw_values.npy")
        _save_group_arrays(group_dir, shap_maps, group_df)
        _save_group_figures(group_dir, shap_maps, group_name)

        per_sample_dir = group_dir / "heatmaps"
        per_sample_dir.mkdir(parents=True, exist_ok=True)
        for i, shap_map in enumerate(shap_maps):
            sample_path = per_sample_dir / f"{int(group_df.loc[i, 'sample_id'])}.png"
            save_publication_heatmap(shap_map, sample_path, title=f"{group_name} sample {i + 1}", cmap="jet")

        avg_map = aggregate_attribution_maps(shap_maps)
        result_summary[group_name] = {
            "n_samples": int(len(group_df)),
            "average_map_path": str(group_dir / "average_attribution_map.npy"),
            "raw_values_path": str(group_dir / "raw_values.npy"),
            "publication_figure": str(group_dir / "publication_average_heatmap.png"),
            "average_map_shape": list(avg_map.shape),
        }

    (output_dir / "summary.json").write_text(json.dumps(result_summary, indent=2), encoding="utf-8")
    return result_summary
