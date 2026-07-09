#!/usr/bin/env python
"""Run GradCAM + quantitative attribution + bias decision rules."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import load_config, merge_configs, project_root, resolve_device  # noqa: E402
from datasets import build_dataloader, build_dataset  # noqa: E402
from evaluation.evaluation_pipeline import collect_predictions  # noqa: E402
from explainability import run_explainability  # noqa: E402
from models.model_factory import build_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Explainability and attribution audit")
    parser.add_argument("--config-dir", type=str, default=str(project_root() / "configs"))
    parser.add_argument("--architecture", type=str, default="resnet18")
    parser.add_argument("--dataset", type=str, default="fairface")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    cfg = merge_configs(
        load_config(config_dir / "dataset.yaml"),
        load_config(config_dir / "training.yaml"),
        load_config(config_dir / "explainability.yaml"),
    )
    cfg["device"] = resolve_device(cfg.get("device", "auto"))

    architectures = [args.architecture]
    if args.architecture.lower() == "all":
        architectures = list(cfg.get("architectures", ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "swin_t"]))

    all_model_rows: list[dict[str, object]] = []
    for architecture in architectures:
        dataset = build_dataset(cfg, dataset_name=args.dataset, split=args.split, synthetic=args.synthetic)
        loader = build_dataloader(
            dataset,
            batch_size=cfg.get("gradcam", {}).get("batch_size", 16),
            shuffle=False,
        )

        model = build_model(architecture)
        ckpt_path = args.checkpoint or (
            Path(cfg.get("training", {}).get("checkpoint_dir", "outputs"))
            / args.dataset
            / architecture
            / "best.pt"
        )
        if Path(ckpt_path).exists():
            state = torch.load(ckpt_path, map_location=cfg["device"], weights_only=False)
            model.load_state_dict(state["model_state_dict"])

        device = cfg["device"]
        model = model.to(device)
        _, y_pred, _, _, records = collect_predictions(model, loader, device)
        for i, rec in enumerate(records):
            rec["y_pred"] = int(y_pred[i])

        out_dir = Path("outputs") / args.dataset / architecture
        results = run_explainability(model, loader, records, cfg, architecture, out_dir)
        all_model_rows.append(
            {
                "architecture": architecture,
                "AC": float(results["ac_report"].get("AC", float("nan"))),
                "mean_iou_face": float(results["metrics_df"]["iou_face"].mean()),
                "mean_fbar": float(results["metrics_df"]["fbar"].mean()),
                "n_bias_anomalies": int(results["bias_report"]["n_anomalies"]),
            }
        )
        print(f"{architecture}: AC={results['ac_report'].get('AC', float('nan')):.3f}")
        print(f"{architecture}: Bias anomalies={results['bias_report']['n_anomalies']}")
        print(f"{architecture}: Results saved to {out_dir}")

    if all_model_rows:
        summary_df = pd.DataFrame(all_model_rows)
        summary_path = Path("outputs") / args.dataset / "quantitative_attribution_model_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Model summary saved to {summary_path}")


if __name__ == "__main__":
    main()
