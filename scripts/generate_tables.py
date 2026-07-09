#!/usr/bin/env python
"""Generate publication-ready tables in CSV, LaTeX, Markdown, and Excel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import load_config, merge_configs, project_root  # noqa: E402
from evaluation.publication_tables import export_publication_tables  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-ready tables")
    parser.add_argument("--config-dir", type=str, default=str(project_root() / "configs"))
    parser.add_argument("--dataset", type=str, default="fairface")
    parser.add_argument(
        "--architectures",
        nargs="*",
        default=["resnet18", "efficientnet_b0", "mobilenet_v3_small", "swin_t"],
    )
    parser.add_argument("--outputs-root", type=str, default="outputs")
    parser.add_argument("--tables-root", type=str, default="figures/tables")
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    merge_configs(
        load_config(config_dir / "dataset.yaml"),
        load_config(config_dir / "training.yaml"),
        load_config(config_dir / "fairness.yaml"),
    )

    exported = export_publication_tables(
        outputs_root=args.outputs_root,
        dataset=args.dataset,
        architectures=list(args.architectures),
        destination_dir=Path(args.tables_root) / args.dataset,
    )
    print(f"Generated {len(exported) - 1} table groups.")
    print(f"Workbook: {exported['workbook']['excel']}")


if __name__ == "__main__":
    main()
