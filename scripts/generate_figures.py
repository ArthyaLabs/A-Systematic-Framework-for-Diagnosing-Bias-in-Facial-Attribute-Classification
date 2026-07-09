#!/usr/bin/env python
"""Generate publication-quality paper figures from saved artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import load_config, merge_configs, project_root  # noqa: E402
from figures.paper_figures import generate_all_figures  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all publication figures")
    parser.add_argument("--config-dir", type=str, default=str(project_root() / "configs"))
    parser.add_argument("--dataset", type=str, default="fairface")
    parser.add_argument("--architectures", nargs="*", default=["resnet18", "efficientnet_b0", "mobilenet_v3_small", "swin_t"])
    parser.add_argument("--outputs-root", type=str, default="outputs")
    parser.add_argument("--figures-root", type=str, default="figures")
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    cfg = merge_configs(
        load_config(config_dir / "dataset.yaml"),
        load_config(config_dir / "training.yaml"),
        load_config(config_dir / "explainability.yaml"),
        load_config(config_dir / "fairness.yaml"),
    )

    generated = generate_all_figures(
        cfg,
        dataset_name=args.dataset,
        architectures=list(args.architectures),
        outputs_root=args.outputs_root,
        figures_root=args.figures_root,
    )
    print(f"Generated {len(generated)} figure files.")
    print(f"Figures saved under {Path(args.figures_root).resolve()}")


if __name__ == "__main__":
    main()
