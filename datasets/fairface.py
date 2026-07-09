"""FairFace dataset ingestion and PyTorch Dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.demographics import FAIRFACE_GENDER_MAP, FAIRFACE_RACE_MAP
from datasets.transforms import build_transforms, load_rgb_image


def load_fairface_labels(csv_paths: list[str | Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in csv_paths]
    df = pd.concat(frames, ignore_index=True)
    df["race"] = df["race"].map(FAIRFACE_RACE_MAP)
    df["gender"] = df["gender"].map(FAIRFACE_GENDER_MAP)
    df["label"] = df["gender"]
    df = df.dropna(subset=["race", "gender"])
    return df


def load_fairface_metadata(metadata_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    required = {"split", "gender", "race", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"FairFace metadata missing columns: {sorted(missing)}")
    return df


def resolve_image_path(row: pd.Series, image_root: Path, image_subdir: str | None) -> Path:
    file_name = row.get("file", row.get("file_list", ""))
    if image_subdir:
        return image_root / image_subdir / file_name
    for candidate in (image_root / file_name, image_root / "train" / file_name, image_root / "val" / file_name):
        if candidate.exists():
            return candidate
    return image_root / file_name


class FairFaceDataset(Dataset):
    def __init__(
        self,
        metadata: pd.DataFrame,
        image_root: str | Path,
        split: str = "train",
        image_size: int = 224,
        train: bool = False,
        image_subdir: str | None = None,
        preprocess_cfg: dict[str, Any] | None = None,
        aug_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.metadata = metadata[metadata["split"] == split].reset_index(drop=True)
        self.image_root = Path(image_root)
        self.image_subdir = image_subdir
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
        path = Path(row["image_path"]) if "image_path" in row and pd.notna(row["image_path"]) else resolve_image_path(
            row, self.image_root, self.image_subdir
        )
        image = load_rgb_image(
            path,
            rgb=bool(self.preprocess_cfg.get("rgb", True)),
            remove_alpha=bool(self.preprocess_cfg.get("remove_alpha", True)),
        )
        tensor = self.transform(image)
        return {
            "image": tensor,
            "gender": int(row["gender"]),
            "race": int(row["race"]),
            "label": int(row["label"]),
            "filepath": str(path),
            "image_path": str(path),
            "mask_path": row.get("mask_path") or "",
            "sample_id": row.get("sample_id", idx),
        }


class SyntheticFairFaceDataset(Dataset):
    """Deterministic synthetic cohort for demos when raw images are unavailable."""

    def __init__(self, n: int = 60, image_size: int = 224, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.image_size = image_size
        self.transform = build_transforms(image_size=image_size, train=False)
        races = rng.integers(0, 4, size=n)
        labels = rng.integers(0, 2, size=n)
        self.records = [
            {"race": int(r), "gender": int(l), "label": int(l), "sample_id": i, "mask_path": None}
            for i, (r, l) in enumerate(zip(races, labels))
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        h = w = self.image_size
        rng = np.random.default_rng(idx + rec["race"] * 17 + rec["label"] * 31)
        img = rng.random((h, w, 3), dtype=np.float32) * 0.25 + 0.1 * rec["race"]
        cx, cy = w // 2, h // 2
        yy, xx = np.mgrid[0:h, 0:w]
        face_mask = ((xx - cx) ** 2 / (0.22 * w) ** 2 + (yy - cy) ** 2 / (0.28 * h) ** 2) <= 1
        img[face_mask] += 0.45 + 0.1 * rec["label"]
        if rec["race"] % 2 == 0:
            img[~face_mask, 1] += 0.35
        tensor = torch.from_numpy(img).permute(2, 0, 1)
        tensor = (tensor - 0.5) / 0.25
        return {
            "image": tensor,
            "label": rec["label"],
            "race": rec["race"],
            "gender": rec["gender"],
            "filepath": f"synthetic_{idx}.png",
            "image_path": f"synthetic_{idx}.png",
            "mask_path": "",
            "sample_id": rec["sample_id"],
            "_face_mask": face_mask.astype(np.float32),
        }
