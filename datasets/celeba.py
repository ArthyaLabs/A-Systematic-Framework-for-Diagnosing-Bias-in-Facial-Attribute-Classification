"""CelebA dataset for cross-dataset transfer evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from torch.utils.data import Dataset

from datasets.demographics import UNKNOWN_RACE
from datasets.transforms import build_transforms, load_rgb_image

PARTITION_MAP = {0: "train", 1: "val", 2: "test"}


def load_celeba_metadata(
    image_root: str | Path,
    attr_txt: str | Path,
    partition_csv: str | Path,
    use_official_split: bool = True,
) -> pd.DataFrame:
    image_root = Path(image_root)
    attrs = pd.read_csv(attr_txt, sep=r"\s+", skiprows=1)
    first_col = attrs.columns[0]
    if first_col.lower() not in {"image_id", "filename"}:
        attrs = attrs.rename(columns={first_col: "image_id"})
    attrs["image_id"] = attrs["image_id"].astype(str)
    attrs["image_path"] = attrs["image_id"].apply(lambda x: str(image_root / x))

    parts = pd.read_csv(partition_csv, sep=r"\s+", header=None, names=["image_id", "partition"])
    parts["image_id"] = parts["image_id"].astype(str)
    df = attrs.merge(parts, on="image_id", how="inner")

    df["gender"] = ((df["Male"] + 1) // 2).astype(int)
    df["label"] = df["gender"]
    df["race"] = UNKNOWN_RACE
    df["sample_id"] = range(len(df))

    if use_official_split:
        df["split"] = df["partition"].map(PARTITION_MAP)
    else:
        df["split"] = "train"
    return df


def load_celeba_processed_metadata(metadata_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    required = {"image_path", "split", "gender", "race", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CelebA metadata missing columns: {sorted(missing)}")
    return df


class CelebADataset(Dataset):
    def __init__(
        self,
        metadata: pd.DataFrame,
        split: str = "test",
        image_size: int = 224,
        train: bool = False,
        preprocess_cfg: dict[str, Any] | None = None,
        aug_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.metadata = metadata[metadata["split"] == split].reset_index(drop=True)
        self.preprocess_cfg = preprocess_cfg or {}
        self.transform = build_transforms(
            image_size=image_size,
            train=train,
            preprocess_cfg=self.preprocess_cfg,
            aug_cfg=aug_cfg,
        )

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.metadata.iloc[idx]
        image = load_rgb_image(
            row["image_path"],
            rgb=bool(self.preprocess_cfg.get("rgb", True)),
            remove_alpha=bool(self.preprocess_cfg.get("remove_alpha", True)),
        )
        return {
            "image": self.transform(image),
            "gender": int(row["gender"]),
            "race": int(row["race"]),
            "label": int(row["label"]),
            "filepath": row["image_path"],
            "image_path": row["image_path"],
            "mask_path": row.get("mask_path") or "",
            "sample_id": row.get("sample_id", idx),
        }
