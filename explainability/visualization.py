"""Attribution visualization utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def overlay_heatmap(
    image: np.ndarray,
    attr_map: np.ndarray,
    save_path: str | Path,
    alpha: float = 0.5,
    cmap: str = "jet",
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(image)
    ax.imshow(attr_map, cmap=cmap, alpha=alpha)
    ax.axis("off")
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_publication_heatmap(
    attr_map: np.ndarray,
    save_path: str | Path,
    *,
    title: str | None = None,
    cmap: str = "magma",
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(attr_map, cmap=cmap)
    if title:
        ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def save_rgb_image(image: np.ndarray, save_path: str | Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    img = np.clip(image, 0, 255).astype(np.uint8)
    Image.fromarray(img).save(save_path)
