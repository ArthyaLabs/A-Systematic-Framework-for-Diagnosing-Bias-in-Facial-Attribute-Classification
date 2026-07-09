#!/usr/bin/env python
"""CLI experiment runner for training, evaluation, explainability, benchmarking, and comparison."""

from __future__ import annotations

import argparse
import json
import sys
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
from evaluation.evaluation_pipeline import collect_predictions, run_evaluation  # noqa: E402
from evaluation.publication_tables import export_publication_tables  # noqa: E402
from explainability import run_explainability  # noqa: E402
from figures.paper_figures import generate_all_figures  # noqa: E402
from models.model_factory import build_model, load_checkpoint  # noqa: E402
from training import train_model  # noqa: E402


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def load_all_configs(config_dir: Path) -> dict[str, Any]:
    return merge_configs(
        load_config(config_dir / "dataset.yaml"),
        load_config(config_dir / "training.yaml"),
        load_config(config_dir / "fairness.yaml"),
        load_config(config_dir / "explainability.yaml"),
    )


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def prepare_experiment_dir(command: str, dataset: str, root: Path) -> Path:
    run_dir = root / f"{timestamp()}_{command}_{dataset}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "outputs").mkdir(exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    (run_dir / "tables").mkdir(exist_ok=True)
    (run_dir / "configs").mkdir(exist_ok=True)
    return run_dir


def snapshot_configs(run_dir: Path, cfg: dict[str, Any], metadata: dict[str, Any]) -> None:
    write_yaml(run_dir / "configs" / "merged_config.yaml", cfg)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def resolve_checkpoint(run_dir: Path, dataset: str, architecture: str, explicit: str | None = None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    candidate = run_dir / "outputs" / dataset / architecture / "best.pt"
    if candidate.exists():
        return candidate
    return None


def generate_reporting_artifacts(cfg: dict[str, Any], run_dir: Path, dataset: str, architectures: list[str]) -> None:
    generate_all_figures(
        cfg,
        dataset_name=dataset,
        architectures=architectures,
        outputs_root=run_dir / "outputs",
        figures_root=run_dir / "figures",
    )
    export_publication_tables(
        outputs_root=run_dir / "outputs",
        dataset=dataset,
        architectures=architectures,
        destination_dir=run_dir / "tables" / dataset,
    )


def run_train(cfg: dict[str, Any], run_dir: Path, dataset: str, architecture: str, synthetic: bool) -> dict[str, Any]:
    loaders = build_dataloaders(cfg, dataset_name=dataset, synthetic=synthetic)
    output_dir = run_dir / "outputs" / dataset / architecture
    model, info = train_model(cfg, loaders, architecture, output_dir)
    return {"model": model, "info": info}


def load_model_for_inference(
    cfg: dict[str, Any],
    architecture: str,
    checkpoint_path: Path | None,
) -> torch.nn.Module:
    model = build_model(architecture)
    if checkpoint_path is not None and checkpoint_path.exists():
        load_checkpoint(model, checkpoint_path, map_location=cfg["device"])
    return model.to(cfg["device"])


def run_eval(cfg: dict[str, Any], run_dir: Path, dataset: str, architecture: str, split: str, synthetic: bool, checkpoint: str | None) -> dict[str, Any]:
    dataset_obj = build_dataset(cfg, dataset_name=dataset, split=split, synthetic=synthetic)
    loader = build_dataloader(
        dataset_obj,
        batch_size=cfg.get("data", {}).get("batch_size", 32),
        shuffle=False,
        num_workers=cfg.get("data", {}).get("num_workers", 0),
    )
    model = load_model_for_inference(cfg, architecture, resolve_checkpoint(run_dir, dataset, architecture, checkpoint))
    output_dir = run_dir / "outputs" / dataset / architecture
    return run_evaluation(model, loader, cfg, dataset, architecture, output_dir)


def run_explain(
    cfg: dict[str, Any],
    run_dir: Path,
    dataset: str,
    architecture: str,
    split: str,
    synthetic: bool,
    checkpoint: str | None,
) -> dict[str, Any]:
    dataset_obj = build_dataset(cfg, dataset_name=dataset, split=split, synthetic=synthetic)
    loader = build_dataloader(
        dataset_obj,
        batch_size=cfg.get("gradcam", {}).get("batch_size", 16),
        shuffle=False,
        num_workers=cfg.get("data", {}).get("num_workers", 0),
    )
    model = load_model_for_inference(cfg, architecture, resolve_checkpoint(run_dir, dataset, architecture, checkpoint))
    _, y_pred, _, _, records = collect_predictions(model, loader, cfg["device"])
    for i, rec in enumerate(records):
        rec["y_pred"] = int(y_pred[i])
    output_dir = run_dir / "outputs" / dataset / architecture
    return run_explainability(model, loader, records, cfg, architecture, output_dir)


def run_benchmark(cfg: dict[str, Any], run_dir: Path, dataset: str, split: str, synthetic: bool) -> pd.DataFrame:
    architectures = list(cfg.get("architectures", ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "swin_t"]))
    rows: list[dict[str, Any]] = []
    for architecture in architectures:
        run_train(cfg, run_dir, dataset, architecture, synthetic)
        eval_results = run_eval(cfg, run_dir, dataset, architecture, split, synthetic, checkpoint=None)
        explain_results = run_explain(cfg, run_dir, dataset, architecture, split, synthetic, checkpoint=None)
        rows.append(
            {
                "architecture": architecture,
                "accuracy": float(eval_results["classification"].get("accuracy", float("nan"))),
                "macro_f1": float(eval_results["classification"].get("macro_f1", float("nan"))),
                "roc_auc": float(eval_results["classification"].get("roc_auc", float("nan"))),
                "AC": float(explain_results["ac_report"].get("AC", float("nan"))),
                "mean_iou_face": float(explain_results["metrics_df"]["iou_face"].mean()),
                "mean_fbar": float(explain_results["metrics_df"]["fbar"].mean()),
                "n_bias_anomalies": int(explain_results["bias_report"]["n_anomalies"]),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "outputs" / dataset / "benchmark_summary.csv", index=False)
    generate_reporting_artifacts(cfg, run_dir, dataset, architectures)
    return df


def run_compare(experiment_dirs: list[Path], destination_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for exp_dir in experiment_dirs:
        metadata_path = exp_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        dataset = metadata.get("dataset", "fairface")
        table_root = exp_dir / "tables" / dataset
        cls_path = table_root / "classification_performance.csv"
        fairness_path = table_root / "fairness_metrics.csv"
        bias_path = table_root / "bias_detection_results.csv"
        cls_df = _read_if_exists(cls_path)
        fair_df = _read_if_exists(fairness_path)
        bias_df = _read_if_exists(bias_path)
        fairness_summary = fair_df.groupby("Architecture", as_index=False)[["DPG", "EOG", "APG"]].mean(numeric_only=True) if not fair_df.empty else pd.DataFrame()
        bias_summary = bias_df.groupby("Architecture", as_index=False)[["bias_flag"]].sum(numeric_only=True).rename(columns={"bias_flag": "flagged_groups"}) if not bias_df.empty else pd.DataFrame()
        merged = cls_df.merge(fairness_summary, how="left", on="Architecture") if not cls_df.empty else pd.DataFrame()
        if not merged.empty and not bias_summary.empty:
            merged = merged.merge(bias_summary, how="left", on="Architecture")
        if not merged.empty:
            merged.insert(0, "experiment", exp_dir.name)
            rows.extend(merged.to_dict(orient="records"))
    out = pd.DataFrame(rows)
    destination_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(destination_dir / "comparison.csv", index=False)
    return out


def _read_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI experiment runner")
    parser.add_argument("--config-dir", type=str, default=str(project_root() / "configs"))
    parser.add_argument("--experiments-root", type=str, default=str(project_root() / "experiments"))

    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("train", "evaluate", "explain"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--dataset", type=str, default="fairface")
        sub.add_argument("--architecture", type=str, default="resnet18")
        sub.add_argument("--split", type=str, default="test")
        sub.add_argument("--synthetic", action="store_true")
        sub.add_argument("--checkpoint", type=str, default=None)
        sub.add_argument("--run-dir", type=str, default=None)

    benchmark = subparsers.add_parser("benchmark")
    benchmark.add_argument("--dataset", type=str, default="fairface")
    benchmark.add_argument("--split", type=str, default="test")
    benchmark.add_argument("--synthetic", action="store_true")
    benchmark.add_argument("--run-dir", type=str, default=None)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--experiment-dirs", nargs="+", required=True)
    compare.add_argument("--output-dir", type=str, default=None)

    args = parser.parse_args()
    config_dir = Path(args.config_dir)
    cfg = load_all_configs(config_dir)
    cfg["device"] = resolve_device(cfg.get("device", "auto"))
    experiments_root = Path(args.experiments_root)

    if args.command == "compare":
        destination = Path(args.output_dir) if args.output_dir else experiments_root / f"{timestamp()}_compare"
        comparison = run_compare([Path(p) for p in args.experiment_dirs], destination)
        print(f"Compared {len(comparison)} rows.")
        print(f"Comparison saved to {destination}")
        return

    run_dir = Path(args.run_dir) if args.run_dir else prepare_experiment_dir(args.command, args.dataset, experiments_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "command": args.command,
        "dataset": args.dataset,
        "architecture": getattr(args, "architecture", None),
        "device": cfg["device"],
        "timestamp": datetime.now().isoformat(),
    }
    snapshot_configs(run_dir, cfg, metadata)

    if args.command == "train":
        run_train(cfg, run_dir, args.dataset, args.architecture, args.synthetic)
        generate_reporting_artifacts(cfg, run_dir, args.dataset, [args.architecture])
        print(f"Training experiment saved to {run_dir}")
        return

    if args.command == "evaluate":
        run_eval(cfg, run_dir, args.dataset, args.architecture, args.split, args.synthetic, args.checkpoint)
        generate_reporting_artifacts(cfg, run_dir, args.dataset, [args.architecture])
        print(f"Evaluation experiment saved to {run_dir}")
        return

    if args.command == "explain":
        run_explain(cfg, run_dir, args.dataset, args.architecture, args.split, args.synthetic, args.checkpoint)
        generate_reporting_artifacts(cfg, run_dir, args.dataset, [args.architecture])
        print(f"Explainability experiment saved to {run_dir}")
        return

    if args.command == "benchmark":
        summary = run_benchmark(cfg, run_dir, args.dataset, args.split, args.synthetic)
        print(f"Benchmark completed for {len(summary)} architectures.")
        print(f"Benchmark experiment saved to {run_dir}")


if __name__ == "__main__":
    main()
