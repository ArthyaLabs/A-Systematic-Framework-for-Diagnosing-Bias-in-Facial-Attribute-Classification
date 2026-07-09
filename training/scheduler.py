"""Learning-rate scheduler factory."""

from __future__ import annotations

from typing import Any

import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR


def build_scheduler(optimizer: optim.Optimizer, cfg: dict[str, Any], epochs: int) -> Any:
    name = cfg.get("name", "cosine").lower()
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(cfg.get("min_lr", 1e-6)))
    if name == "step":
        return StepLR(optimizer, step_size=int(cfg.get("step_size", 10)), gamma=float(cfg.get("gamma", 0.1)))
    return None
