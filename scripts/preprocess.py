#!/usr/bin/env python
"""Preprocess datasets: stratified splits + MTCNN masks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import load_config, project_root, resolve_device  # noqa: E402
from datasets.preprocessing import run_preprocessing  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess FairFace and CelebA")
    parser.add_argument("--config", type=str, default=str(project_root() / "configs" / "dataset.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))
    run_preprocessing(cfg, device=device)
    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
