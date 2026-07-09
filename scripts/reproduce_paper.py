#!/usr/bin/env python
"""End-to-end paper reproduction pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import load_config, merge_configs, project_root, resolve_device  # noqa: E402
from datasets import build_dataloader, build_dataloaders, build_dataset  # noqa: E402
from datasets.preprocessing import run_preprocessing  # noqa: E402
from evaluation.evaluation_pipeline import collect_predictions, run_evaluation  # noqa: E402
from evaluation.publication_tables import export_publication_tables  # noqa: E402
from explainability import run_explainability  # noqa: E402
from figures.paper_figures import generate_all_figures  # noqa: E402
from models.model_factory import build_model, load_checkpoint  # noqa: E402
from training import train_model  # noqa: E402


FAIRFACE_INFO_URL = "https://github.com/joojs/fairface"
CELEBA_INFO_URL = "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html"


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def load_all_configs(config_dir: Path) -> dict[str, Any]:
    return merge_configs(
        load_config(config_dir / "dataset.yaml"),
        load_config(config_dir / "training.yaml"),
        load_config(config_dir / "fairness.yaml"),
        load_config(config_dir / "explainability.yaml"),
    )


def prepare_run_dir(root: Path, dataset: str) -> Path:
    run_dir = root / f"{now_stamp()}_reproduce_paper_{dataset}"
    for sub in ("configs", "outputs", "figures", "tables", "reports", "logs"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def snapshot_configs(run_dir: Path, cfg: dict[str, Any]) -> None:
    write_yaml(run_dir / "configs" / "merged_config.yaml", cfg)


def dataset_present(cfg: dict[str, Any], dataset_name: str) -> bool:
    ds_cfg = cfg["datasets"][dataset_name]
    if dataset_name == "fairface":
        return (
            Path(ds_cfg["image_root"]).exists()
            and all(Path(p).exists() for p in ds_cfg["label_csvs"])
        )
    if dataset_name == "celeba":
        return (
            Path(ds_cfg["image_root"]).exists()
            and Path(ds_cfg["attr_txt"]).exists()
            and Path(ds_cfg["partition_csv"]).exists()
        )
    return False


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, destination)


def maybe_download_datasets(cfg: dict[str, Any], download: bool) -> list[str]:
    notes: list[str] = []
    if dataset_present(cfg, "fairface"):
        notes.append("FairFace dataset already present locally.")
    elif download:
        notes.append(
            "FairFace download was requested, but the repository only includes the public landing page by default. "
            f"Add images/labels manually or provide direct URLs. Reference: {FAIRFACE_INFO_URL}"
        )
    else:
        notes.append(f"FairFace not found locally. Manual download required: {FAIRFACE_INFO_URL}")

    if dataset_present(cfg, "celeba"):
        notes.append("CelebA dataset already present locally.")
    elif download:
        notes.append(
            "CelebA download was requested, but the dataset requires manual access/terms acceptance. "
            f"Place files locally first. Reference: {CELEBA_INFO_URL}"
        )
    else:
        notes.append(f"CelebA not found locally. Manual download required: {CELEBA_INFO_URL}")
    return notes


def resolve_checkpoint(run_dir: Path, dataset: str, architecture: str) -> Path | None:
    path = run_dir / "outputs" / dataset / architecture / "best.pt"
    return path if path.exists() else None


def load_model_for_inference(cfg: dict[str, Any], architecture: str, checkpoint_path: Path | None) -> torch.nn.Module:
    model = build_model(architecture)
    if checkpoint_path is not None and checkpoint_path.exists():
        load_checkpoint(model, checkpoint_path, map_location=cfg["device"])
    return model.to(cfg["device"])


def run_training_stage(cfg: dict[str, Any], run_dir: Path, dataset: str, architectures: list[str], synthetic: bool) -> list[dict[str, Any]]:
    loaders = build_dataloaders(cfg, dataset_name=dataset, synthetic=synthetic)
    training_rows: list[dict[str, Any]] = []
    for architecture in architectures:
        output_dir = run_dir / "outputs" / dataset / architecture
        _, info = train_model(cfg, loaders, architecture, output_dir)
        training_rows.append(
            {
                "architecture": architecture,
                "checkpoint": info.get("checkpoint"),
                "best_metric": info.get("best_metric"),
                "history_path": info.get("history_path"),
            }
        )
    pd.DataFrame(training_rows).to_csv(run_dir / "outputs" / dataset / "training_summary.csv", index=False)
    return training_rows


def run_evaluation_stage(cfg: dict[str, Any], run_dir: Path, dataset: str, architectures: list[str], split: str, synthetic: bool) -> list[dict[str, Any]]:
    eval_rows: list[dict[str, Any]] = []
    dataset_obj = build_dataset(cfg, dataset_name=dataset, split=split, synthetic=synthetic)
    loader = build_dataloader(
        dataset_obj,
        batch_size=cfg.get("data", {}).get("batch_size", 32),
        shuffle=False,
        num_workers=cfg.get("data", {}).get("num_workers", 0),
    )
    for architecture in architectures:
        model = load_model_for_inference(cfg, architecture, resolve_checkpoint(run_dir, dataset, architecture))
        output_dir = run_dir / "outputs" / dataset / architecture
        results = run_evaluation(model, loader, cfg, dataset, architecture, output_dir)
        eval_rows.append(
            {
                "architecture": architecture,
                "accuracy": results["classification"].get("accuracy"),
                "macro_f1": results["classification"].get("macro_f1"),
                "roc_auc": results["classification"].get("roc_auc"),
            }
        )
    pd.DataFrame(eval_rows).to_csv(run_dir / "outputs" / dataset / "evaluation_summary.csv", index=False)
    return eval_rows


def run_explainability_stage(cfg: dict[str, Any], run_dir: Path, dataset: str, architectures: list[str], split: str, synthetic: bool) -> list[dict[str, Any]]:
    explain_rows: list[dict[str, Any]] = []
    dataset_obj = build_dataset(cfg, dataset_name=dataset, split=split, synthetic=synthetic)
    loader = build_dataloader(
        dataset_obj,
        batch_size=cfg.get("gradcam", {}).get("batch_size", 16),
        shuffle=False,
        num_workers=cfg.get("data", {}).get("num_workers", 0),
    )
    for architecture in architectures:
        model = load_model_for_inference(cfg, architecture, resolve_checkpoint(run_dir, dataset, architecture))
        _, y_pred, _, _, records = collect_predictions(model, loader, cfg["device"])
        for i, rec in enumerate(records):
            rec["y_pred"] = int(y_pred[i])
        output_dir = run_dir / "outputs" / dataset / architecture
        results = run_explainability(model, loader, records, cfg, architecture, output_dir)
        explain_rows.append(
            {
                "architecture": architecture,
                "AC": float(results["ac_report"].get("AC", float("nan"))),
                "mean_iou_face": float(results["metrics_df"]["iou_face"].mean()),
                "mean_fbar": float(results["metrics_df"]["fbar"].mean()),
                "n_bias_anomalies": int(results["bias_report"]["n_anomalies"]),
                "bias_detected": bool(results["bias_detection_report"]["summary"]["any_bias_detected"]),
            }
        )
    summary_df = pd.DataFrame(explain_rows)
    summary_df.to_csv(run_dir / "outputs" / dataset / "quantitative_attribution_model_summary.csv", index=False)
    return explain_rows


def generate_publication_artifacts(cfg: dict[str, Any], run_dir: Path, dataset: str, architectures: list[str]) -> dict[str, Any]:
    figures = generate_all_figures(
        cfg,
        dataset_name=dataset,
        architectures=architectures,
        outputs_root=run_dir / "outputs",
        figures_root=run_dir / "figures",
    )
    tables = export_publication_tables(
        outputs_root=run_dir / "outputs",
        dataset=dataset,
        architectures=architectures,
        destination_dir=run_dir / "tables" / dataset,
    )
    return {"figures": figures, "tables": tables}


def generate_final_report(
    run_dir: Path,
    cfg: dict[str, Any],
    dataset: str,
    architectures: list[str],
    dataset_notes: list[str],
    artifacts: dict[str, Any],
) -> Path:
    train_summary = _read_if_exists(run_dir / "outputs" / dataset / "training_summary.csv")
    eval_summary = _read_if_exists(run_dir / "outputs" / dataset / "evaluation_summary.csv")
    explain_summary = _read_if_exists(run_dir / "outputs" / dataset / "quantitative_attribution_model_summary.csv")

    lines = [
        "# Paper Reproduction Report",
        "",
        f"Generated: {datetime.now().isoformat()}",
        "",
        "## Workflow",
        "",
        "1. Dataset availability/download check",
        "2. Preprocess data and generate facial masks",
        "3. Train all four architectures",
        "4. Evaluate performance and fairness metrics",
        "5. Run SHAP, LIME, and GradCAM explainability",
        "6. Compute quantitative attribution metrics and bias detection",
        "7. Generate publication-ready tables and figures",
        "",
        "## Dataset Notes",
        "",
    ]
    lines.extend([f"- {note}" for note in dataset_notes])
    lines.extend(["", "## Architectures", ""])
    lines.extend([f"- `{arch}`" for arch in architectures])

    if not train_summary.empty:
        lines.extend(["", "## Training Summary", "", train_summary.to_markdown(index=False)])
    if not eval_summary.empty:
        lines.extend(["", "## Evaluation Summary", "", eval_summary.to_markdown(index=False)])
    if not explain_summary.empty:
        lines.extend(["", "## Attribution and Bias Summary", "", explain_summary.to_markdown(index=False)])

    lines.extend(
        [
            "",
            "## Publication Outputs",
            "",
            f"- Figures directory: `{run_dir / 'figures'}`",
            f"- Tables directory: `{run_dir / 'tables' / dataset}`",
            f"- Outputs directory: `{run_dir / 'outputs' / dataset}`",
            "",
            "## Table Workbook",
            "",
            f"- `{artifacts['tables']['workbook']['excel']}`",
            "",
            "## Figure Count",
            "",
            f"- {len(artifacts['figures'])} figure files generated",
        ]
    )

    report_path = run_dir / "reports" / "paper_reproduction_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    json_report = {
        "dataset": dataset,
        "architectures": architectures,
        "dataset_notes": dataset_notes,
        "training_summary": train_summary.to_dict(orient="records"),
        "evaluation_summary": eval_summary.to_dict(orient="records"),
        "explainability_summary": explain_summary.to_dict(orient="records"),
        "figures": artifacts["figures"],
        "tables": artifacts["tables"],
        "report_markdown": str(report_path),
    }
    (run_dir / "reports" / "paper_reproduction_report.json").write_text(
        json.dumps(json_report, indent=2),
        encoding="utf-8",
    )
    return report_path


def _read_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the complete paper workflow")
    parser.add_argument("--config-dir", type=str, default=str(project_root() / "configs"))
    parser.add_argument("--experiments-root", type=str, default=str(project_root() / "experiments"))
    parser.add_argument("--dataset", type=str, default="fairface")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--download-datasets", action="store_true")
    parser.add_argument(
        "--architectures",
        nargs="*",
        default=["resnet18", "efficientnet_b0", "mobilenet_v3_small", "swin_t"],
    )
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    cfg = load_all_configs(config_dir)
    cfg["device"] = resolve_device(cfg.get("device", "auto"))

    run_dir = prepare_run_dir(Path(args.experiments_root), args.dataset)
    snapshot_configs(run_dir, cfg)

    dataset_notes = maybe_download_datasets(cfg, args.download_datasets)
    if not args.synthetic and not dataset_present(cfg, args.dataset):
        dataset_notes.append("Requested real-data reproduction but dataset files are missing; consider rerunning with --synthetic.")
    effective_synthetic = args.synthetic or not dataset_present(cfg, args.dataset)

    if not effective_synthetic:
        run_preprocessing(cfg, device=cfg["device"])
    else:
        dataset_notes.append("Preprocessing and facial mask generation on raw datasets were skipped because synthetic/demo mode is active.")
    run_training_stage(cfg, run_dir, args.dataset, list(args.architectures), effective_synthetic)
    run_evaluation_stage(cfg, run_dir, args.dataset, list(args.architectures), args.split, effective_synthetic)
    run_explainability_stage(cfg, run_dir, args.dataset, list(args.architectures), args.split, effective_synthetic)
    artifacts = generate_publication_artifacts(cfg, run_dir, args.dataset, list(args.architectures))
    report_path = generate_final_report(run_dir, cfg, args.dataset, list(args.architectures), dataset_notes, artifacts)

    print(f"Paper reproduction completed: {run_dir}")
    print(f"Final report: {report_path}")


if __name__ == "__main__":
    main()
