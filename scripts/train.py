#!/usr/bin/env python
"""Train gender classifiers on FairFace (or synthetic demo cohort)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import load_config, merge_configs, project_root, resolve_device  # noqa: E402
from datasets import build_dataloaders  # noqa: E402
from training.trainer import train_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fairness-XAI models")
    parser.add_argument("--config-dir", type=str, default=str(project_root() / "configs"))
    parser.add_argument("--architecture", type=str, default="resnet18")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic demo data")
    parser.add_argument("--dataset", type=str, default="fairface")
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    cfg = merge_configs(
        load_config(config_dir / "dataset.yaml"),
        load_config(config_dir / "training.yaml"),
    )
    cfg["device"] = resolve_device(cfg.get("device", "auto"))

    loaders = build_dataloaders(cfg, dataset_name=args.dataset, synthetic=args.synthetic)
    out_dir = Path(cfg.get("training", {}).get("checkpoint_dir", "outputs")) / args.dataset / args.architecture
    model, info = train_model(cfg, loaders, args.architecture, out_dir)
    print(f"Training complete. Checkpoint: {info['checkpoint']}")


if __name__ == "__main__":
    main()
