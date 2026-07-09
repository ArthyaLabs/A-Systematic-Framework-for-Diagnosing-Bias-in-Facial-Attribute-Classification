#!/usr/bin/env python
"""Evaluate trained models: classification + fairness metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import load_config, merge_configs, project_root, resolve_device  # noqa: E402
from datasets import build_dataloader, build_dataset  # noqa: E402
from evaluation.evaluation_pipeline import run_evaluation  # noqa: E402
from models.model_factory import build_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fairness metrics")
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
        load_config(config_dir / "fairness.yaml"),
    )
    cfg["device"] = resolve_device(cfg.get("device", "auto"))

    dataset = build_dataset(cfg, dataset_name=args.dataset, split=args.split, synthetic=args.synthetic)
    loader = build_dataloader(
        dataset,
        batch_size=cfg.get("data", {}).get("batch_size", 32),
        shuffle=False,
        num_workers=cfg.get("data", {}).get("num_workers", 0),
    )

    model = build_model(args.architecture)
    ckpt_path = args.checkpoint or (
        Path(cfg.get("training", {}).get("checkpoint_dir", "outputs"))
        / args.dataset
        / args.architecture
        / "best.pt"
    )
    if Path(ckpt_path).exists():
        state = torch.load(ckpt_path, map_location=cfg["device"], weights_only=False)
        model.load_state_dict(state["model_state_dict"])

    out_dir = Path(cfg.get("fairness", {}).get("reporting", {}).get("output_dir", "outputs")) / args.dataset / args.architecture
    results = run_evaluation(model, loader, cfg, args.dataset, args.architecture, out_dir)
    print(f"Accuracy: {results['classification']['accuracy']:.3f}")
    print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()
