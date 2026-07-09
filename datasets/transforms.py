"""Image loading and configurable transforms for training/evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image
import torchvision.transforms as T


def load_rgb_image(
    path: str | Path,
    *,
    rgb: bool = True,
    remove_alpha: bool = True,
) -> Image.Image:
    image = Image.open(path)
    if remove_alpha and "A" in image.getbands():
        background = Image.new("RGB", image.size, (0, 0, 0))
        background.paste(image.convert("RGBA"), mask=image.getchannel("A"))
        image = background
    elif rgb:
        image = image.convert("RGB")
    return image


def build_transforms(
    *,
    image_size: int = 224,
    train: bool = False,
    preprocess_cfg: dict[str, Any] | None = None,
    aug_cfg: dict[str, Any] | None = None,
) -> T.Compose:
    preprocess_cfg = preprocess_cfg or {}
    aug_cfg = aug_cfg or {}

    resize = preprocess_cfg.get("resize", [image_size, image_size])
    mean = preprocess_cfg.get("imagenet_normalization", {}).get("mean", [0.485, 0.456, 0.406])
    std = preprocess_cfg.get("imagenet_normalization", {}).get("std", [0.229, 0.224, 0.225])
    normalize = T.Normalize(mean=mean, std=std)

    transforms: list[Any] = [T.Resize(tuple(resize))]
    if train:
        flip_prob = float(aug_cfg.get("horizontal_flip_prob", 0.5))
        if flip_prob > 0:
            transforms.append(T.RandomHorizontalFlip(p=flip_prob))
        jitter = aug_cfg.get("color_jitter", {})
        if any(float(jitter.get(key, 0.0)) > 0 for key in ("brightness", "contrast", "saturation", "hue")):
            transforms.append(
                T.ColorJitter(
                    brightness=float(jitter.get("brightness", 0.0)),
                    contrast=float(jitter.get("contrast", 0.0)),
                    saturation=float(jitter.get("saturation", 0.0)),
                    hue=float(jitter.get("hue", 0.0)),
                )
            )
    transforms.extend([T.ToTensor(), normalize])
    return T.Compose(transforms)
