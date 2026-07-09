"""Generate publication-quality figures for the fairness XAI paper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from datasets import build_dataset


FIG_DPI = 300


def _ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_figure(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _denormalize_image(image_tensor) -> np.ndarray:
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image = (image * std) + mean
    image = np.clip(image, 0.0, 1.0)
    return image


def _image_grid(images: list[np.ndarray], titles: list[str], cols: int = 4) -> plt.Figure:
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for ax in axes[len(images) :]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def generate_dataset_examples(cfg: dict[str, Any], dataset_name: str, output_dir: str | Path, n_examples: int = 8) -> None:
    dataset = build_dataset(cfg, dataset_name=dataset_name, split="train", synthetic=False)
    images: list[np.ndarray] = []
    titles: list[str] = []
    for idx in range(min(n_examples, len(dataset))):
        sample = dataset[idx]
        images.append(_denormalize_image(sample["image"]))
        titles.append(f"race={sample['race']} gender={sample['gender']}")
    fig = _image_grid(images, titles, cols=min(4, max(1, len(images))))
    _save_figure(fig, Path(output_dir) / f"{dataset_name}_dataset_examples")


def generate_training_curves(outputs_root: str | Path, dataset_name: str, architectures: list[str], output_dir: str | Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for architecture in architectures:
        history_path = Path(outputs_root) / dataset_name / architecture / "training_history.json"
        if not history_path.exists():
            continue
        history = pd.DataFrame(json.loads(history_path.read_text(encoding="utf-8")))
        if history.empty:
            continue
        axes[0].plot(history["epoch"], history["train_loss"], label=architecture)
        if "val_loss" in history:
            axes[1].plot(history["epoch"], history["val_loss"], label=architecture)
    axes[0].set_title("Training Loss")
    axes[1].set_title("Validation Loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    _save_figure(fig, Path(output_dir) / "training_curves")


def generate_fairness_bar_charts(outputs_root: str | Path, dataset_name: str, architectures: list[str], output_dir: str | Path) -> None:
    rows: list[dict[str, Any]] = []
    for architecture in architectures:
        path = Path(outputs_root) / dataset_name / architecture / "fairness_summary.json"
        if not path.exists():
            continue
        data = _load_json(path)
        for attr, gaps in data.get("gaps", {}).items():
            rows.append({"architecture": architecture, "attribute": attr, "metric": "DPG", "value": gaps.get("DPG", np.nan)})
            rows.append({"architecture": architecture, "attribute": attr, "metric": "EOG", "value": gaps.get("EOG", np.nan)})
            rows.append({"architecture": architecture, "attribute": attr, "metric": "APG", "value": gaps.get("APG", np.nan)})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=df, x="architecture", y="value", hue="metric", ax=ax)
    ax.set_title("Fairness Gap Comparison")
    ax.set_ylabel("Gap")
    fig.tight_layout()
    _save_figure(fig, Path(output_dir) / "fairness_bar_charts")


def _make_collage_from_paths(image_paths: list[Path], titles: list[str], out_base: Path) -> None:
    existing = [(p, t) for p, t in zip(image_paths, titles) if p.exists()]
    if not existing:
        return
    images = [np.array(Image.open(p).convert("RGB")) for p, _ in existing]
    labels = [t for _, t in existing]
    fig = _image_grid(images, labels, cols=min(3, max(1, len(images))))
    _save_figure(fig, out_base)


def generate_shap_figures(outputs_root: str | Path, dataset_name: str, architectures: list[str], output_dir: str | Path) -> None:
    paths, titles = [], []
    for architecture in architectures:
        for group in ("correct", "incorrect"):
            p = Path(outputs_root) / dataset_name / architecture / "shap" / group / "publication_average_heatmap.png"
            paths.append(p)
            titles.append(f"{architecture} {group}")
    _make_collage_from_paths(paths, titles, Path(output_dir) / "shap_figures")


def generate_lime_figures(outputs_root: str | Path, dataset_name: str, architectures: list[str], output_dir: str | Path) -> None:
    paths, titles = [], []
    for architecture in architectures:
        for group, sign in (("correct", "positive"), ("incorrect", "negative")):
            p = Path(outputs_root) / dataset_name / architecture / "lime" / group / f"{sign}_summary_figure.png"
            paths.append(p)
            titles.append(f"{architecture} {group} {sign}")
    _make_collage_from_paths(paths, titles, Path(output_dir) / "lime_figures")


def generate_gradcam_overlays(outputs_root: str | Path, dataset_name: str, architectures: list[str], output_dir: str | Path, n_per_model: int = 4) -> None:
    paths, titles = [], []
    for architecture in architectures:
        csv_path = Path(outputs_root) / dataset_name / architecture / "gradcam" / "gradcam_artifacts.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path).head(n_per_model)
        for _, row in df.iterrows():
            paths.append(Path(row["overlay_path"]))
            titles.append(f"{architecture} sample {int(row['sample_id'])}")
    _make_collage_from_paths(paths, titles, Path(output_dir) / "gradcam_overlays")


def generate_metric_distributions(outputs_root: str | Path, dataset_name: str, architectures: list[str], metric: str, output_dir: str | Path) -> None:
    rows = []
    for architecture in architectures:
        path = Path(outputs_root) / dataset_name / architecture / "attribution_metrics.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if metric not in df.columns:
            continue
        df = df.copy()
        df["architecture"] = architecture
        rows.append(df)
    if not rows:
        return
    data = pd.concat(rows, ignore_index=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=data, x="architecture", y=metric, hue="race", ax=ax)
    ax.set_title(f"{metric.upper()} Distribution by Race")
    fig.tight_layout()
    _save_figure(fig, Path(output_dir) / f"{metric}_plots")


def generate_attention_consistency_plot(outputs_root: str | Path, dataset_name: str, architectures: list[str], output_dir: str | Path) -> None:
    rows = []
    for architecture in architectures:
        path = Path(outputs_root) / dataset_name / architecture / "attention_consistency.json"
        if not path.exists():
            continue
        data = _load_json(path)
        rows.append({"architecture": architecture, "AC": data.get("AC", np.nan)})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=df, x="architecture", y="AC", ax=ax)
    ax.axhline(0.7, color="red", linestyle="--", linewidth=1)
    ax.set_title("Attention Consistency by Architecture")
    fig.tight_layout()
    _save_figure(fig, Path(output_dir) / "attention_consistency_plots")


def generate_radar_comparison(outputs_root: str | Path, dataset_name: str, output_dir: str | Path) -> None:
    summary_path = Path(outputs_root) / dataset_name / "quantitative_attribution_model_summary.csv"
    if not summary_path.exists():
        return
    df = pd.read_csv(summary_path)
    if df.empty:
        return
    metrics = ["AC", "mean_iou_face", "mean_fbar"]
    values = df[metrics].fillna(0.0).to_numpy()
    max_vals = np.maximum(values.max(axis=0), 1e-8)
    values = values / max_vals
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, polar=True)
    for idx, row in df.iterrows():
        series = values[idx].tolist()
        series += series[:1]
        ax.plot(angles, series, label=row["architecture"])
        ax.fill(angles, series, alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(["AC", "IoU", "FBAR"])
    ax.set_title("Architecture Radar Comparison")
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    _save_figure(fig, Path(output_dir) / "radar_comparison")


def generate_heatmaps(outputs_root: str | Path, dataset_name: str, architectures: list[str], output_dir: str | Path) -> None:
    rows = []
    for architecture in architectures:
        path = Path(outputs_root) / dataset_name / architecture / "demographic_group_attribution_summary.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if {"race", "mean_iou_face", "mean_fbar"}.issubset(df.columns):
            for _, row in df.iterrows():
                rows.append(
                    {
                        "architecture": architecture,
                        "race": row["race"],
                        "mean_iou_face": row["mean_iou_face"],
                        "mean_fbar": row["mean_fbar"],
                    }
                )
    data = pd.DataFrame(rows)
    if data.empty:
        return
    for metric in ("mean_iou_face", "mean_fbar"):
        pivot = data.pivot(index="race", columns="architecture", values=metric)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="mako", ax=ax)
        ax.set_title(f"{metric} Heatmap")
        fig.tight_layout()
        _save_figure(fig, Path(output_dir) / f"{metric}_heatmap")


def generate_all_figures(
    cfg: dict[str, Any],
    *,
    dataset_name: str,
    architectures: list[str],
    outputs_root: str | Path = "outputs",
    figures_root: str | Path = "figures",
) -> list[str]:
    figures_root = _ensure_dir(figures_root)
    generated: list[str] = []

    generators = [
        lambda: generate_dataset_examples(cfg, dataset_name, figures_root / "dataset_examples"),
        lambda: generate_training_curves(outputs_root, dataset_name, architectures, figures_root / "training_curves"),
        lambda: generate_fairness_bar_charts(outputs_root, dataset_name, architectures, figures_root / "fairness"),
        lambda: generate_shap_figures(outputs_root, dataset_name, architectures, figures_root / "shap"),
        lambda: generate_lime_figures(outputs_root, dataset_name, architectures, figures_root / "lime"),
        lambda: generate_gradcam_overlays(outputs_root, dataset_name, architectures, figures_root / "gradcam"),
        lambda: generate_metric_distributions(outputs_root, dataset_name, architectures, "iou_face", figures_root / "iou"),
        lambda: generate_metric_distributions(outputs_root, dataset_name, architectures, "fbar", figures_root / "fbar"),
        lambda: generate_attention_consistency_plot(outputs_root, dataset_name, architectures, figures_root / "attention_consistency"),
        lambda: generate_radar_comparison(outputs_root, dataset_name, figures_root / "comparison"),
        lambda: generate_heatmaps(outputs_root, dataset_name, architectures, figures_root / "heatmaps"),
    ]
    for fn in generators:
        try:
            fn()
        except Exception:
            continue

    for file in sorted(figures_root.rglob("*")):
        if file.is_file() and file.suffix.lower() in {".png", ".pdf"}:
            generated.append(str(file))
    return generated
