"""Dataset builders and dataloader utilities."""

from __future__ import annotations

from typing import Any

import pandas as pd
from torch.utils.data import DataLoader, Dataset

from datasets.celeba import CelebADataset, load_celeba_processed_metadata
from datasets.fairface import FairFaceDataset, SyntheticFairFaceDataset, load_fairface_metadata


def build_dataset(
    cfg: dict[str, Any],
    dataset_name: str = "fairface",
    split: str = "train",
    synthetic: bool = False,
) -> Dataset:
    if synthetic:
        n = cfg.get("demo", {}).get("n_samples", 60)
        return SyntheticFairFaceDataset(n=n, image_size=cfg.get("data", {}).get("image_size", 224))

    ds_cfg = cfg["datasets"][dataset_name]
    preprocess_cfg = cfg.get("preprocessing", {})
    aug_cfg = cfg.get("augmentation", {})
    image_size = cfg.get("data", {}).get("image_size", 224)

    if dataset_name == "fairface":
        metadata = load_fairface_metadata(ds_cfg["metadata_csv"])
        return FairFaceDataset(
            metadata=metadata,
            image_root=ds_cfg["image_root"],
            split=split,
            image_size=image_size,
            train=split == "train",
            image_subdir=ds_cfg.get("image_subdir"),
            preprocess_cfg=preprocess_cfg,
            aug_cfg=aug_cfg,
        )
    if dataset_name == "celeba":
        metadata = load_celeba_processed_metadata(ds_cfg["metadata_csv"])
        return CelebADataset(
            metadata=metadata,
            split=split,
            image_size=image_size,
            train=split == "train",
            preprocess_cfg=preprocess_cfg,
            aug_cfg=aug_cfg,
        )
    raise ValueError(f"Unknown dataset: {dataset_name}")


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def build_dataloaders(cfg: dict[str, Any], dataset_name: str = "fairface", synthetic: bool = False) -> dict[str, DataLoader]:
    batch_size = cfg.get("data", {}).get("batch_size", 32)
    num_workers = cfg.get("data", {}).get("num_workers", 0)
    loaders: dict[str, DataLoader] = {}
    for split, shuffle in (("train", True), ("val", False), ("test", False)):
        ds = build_dataset(cfg, dataset_name=dataset_name, split=split, synthetic=synthetic)
        loaders[split] = build_dataloader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return loaders
