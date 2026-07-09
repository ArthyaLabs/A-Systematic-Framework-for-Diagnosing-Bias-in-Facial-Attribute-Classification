"""Stratified splits and metadata generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from datasets.celeba import load_celeba_metadata
from datasets.fairface import load_fairface_labels, resolve_image_path
from datasets.mtcnn_masks import generate_masks_for_metadata


def stratified_split(
    df: pd.DataFrame,
    stratify_columns: list[str] | tuple[str, ...] = ("race", "gender"),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    if not stratify_columns:
        raise ValueError("At least one stratify column is required")

    df = df.copy()
    missing = [col for col in stratify_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Cannot stratify on missing columns: {missing}")

    df["_stratify"] = df[list(stratify_columns)].astype(str).agg("__".join, axis=1)
    min_group_size = int(df["_stratify"].value_counts().min())
    if min_group_size < 2:
        raise ValueError(
            "Each race/gender stratum must contain at least 2 samples for stratified splitting. "
            f"Smallest stratum has {min_group_size} sample(s)."
        )

    try:
        train_df, temp_df = train_test_split(
            df, train_size=train_ratio, stratify=df["_stratify"], random_state=seed
        )
    except ValueError as exc:
        raise ValueError(
            "Stratified train split failed for the requested race/gender strata. "
            "Each combined race/gender group must have enough samples for the target split ratios."
        ) from exc
    relative_val = val_ratio / (val_ratio + test_ratio)
    try:
        val_df, test_df = train_test_split(
            temp_df, train_size=relative_val, stratify=temp_df["_stratify"], random_state=seed
        )
    except ValueError as exc:
        raise ValueError(
            "Stratified validation/test split failed after the initial train split. "
            "Increase the number of samples per race/gender stratum or adjust the split ratios."
        ) from exc
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    return pd.concat([train_df, val_df, test_df], ignore_index=True).drop(columns=["_stratify"])


def build_fairface_metadata(cfg: dict[str, Any]) -> pd.DataFrame:
    ds_cfg = cfg["datasets"]["fairface"]
    df = load_fairface_labels(ds_cfg["label_csvs"])
    split_cfg = ds_cfg.get("split", {"train": 0.70, "val": 0.15, "test": 0.15})
    out = stratified_split(
        df,
        stratify_columns=ds_cfg.get("stratify_on", ["race", "gender"]),
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        test_ratio=split_cfg["test"],
        seed=cfg.get("seed", 42),
    )
    out["sample_id"] = range(len(out))
    image_root = Path(ds_cfg["image_root"])
    out["image_path"] = out.apply(
        lambda row: str(resolve_image_path(row, image_root, ds_cfg.get("image_subdir"))),
        axis=1,
    )
    out["filepath"] = out["image_path"]
    return out


def build_celeba_metadata(cfg: dict[str, Any]) -> pd.DataFrame:
    ds_cfg = cfg["datasets"]["celeba"]
    df = load_celeba_metadata(
        image_root=ds_cfg["image_root"],
        attr_txt=ds_cfg["attr_txt"],
        partition_csv=ds_cfg["partition_csv"],
        use_official_split=ds_cfg.get("use_official_split", True),
    )
    if not ds_cfg.get("use_official_split", True):
        split_cfg = ds_cfg.get("split", {"train": 0.70, "val": 0.15, "test": 0.15})
        df = stratified_split(
            df,
            stratify_columns=ds_cfg.get("stratify_on", ["race", "gender"]),
            train_ratio=split_cfg["train"],
            val_ratio=split_cfg["val"],
            test_ratio=split_cfg["test"],
            seed=cfg.get("seed", 42),
        )
    df["filepath"] = df["image_path"]
    return df


def run_preprocessing(cfg: dict[str, Any], device: str = "cpu") -> dict[str, pd.DataFrame]:
    processed_dir = Path(cfg["datasets"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = Path(cfg["datasets"]["masks_dir"])
    masks_dir.mkdir(parents=True, exist_ok=True)
    mask_visualizations_dir = Path(cfg["datasets"].get("mask_visualizations_dir", "data/mask_visualizations"))
    mask_visualizations_dir.mkdir(parents=True, exist_ok=True)
    mask_metadata_dir = Path(cfg["datasets"].get("mask_metadata_dir", "data/mask_metadata"))
    mask_metadata_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, pd.DataFrame] = {}

    if cfg["datasets"]["fairface"].get("enabled", True):
        ff = build_fairface_metadata(cfg)
        if cfg["datasets"]["fairface"].get("generate_masks", True):
            ff = generate_masks_for_metadata(
                ff,
                masks_dir=masks_dir / "fairface",
                image_col="image_path",
                device=device,
                visualization_dir=mask_visualizations_dir / "fairface",
                metadata_dir=mask_metadata_dir / "fairface",
            )
        out_path = Path(cfg["datasets"]["fairface"]["metadata_csv"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ff.to_csv(out_path, index=False)
        results["fairface"] = ff

    if cfg["datasets"]["celeba"].get("enabled", True):
        cb = build_celeba_metadata(cfg)
        if cfg["datasets"]["celeba"].get("generate_masks", True):
            cb = generate_masks_for_metadata(
                cb,
                masks_dir=masks_dir / "celeba",
                image_col="image_path",
                device=device,
                visualization_dir=mask_visualizations_dir / "celeba",
                metadata_dir=mask_metadata_dir / "celeba",
            )
        out_path = Path(cfg["datasets"]["celeba"]["metadata_csv"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cb.to_csv(out_path, index=False)
        results["celeba"] = cb

    return results
