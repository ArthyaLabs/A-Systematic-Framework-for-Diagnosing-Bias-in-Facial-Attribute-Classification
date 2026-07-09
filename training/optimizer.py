"""Optimizer factory."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
import torch.optim as optim


def build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> optim.Optimizer:
    lr = float(cfg.get("learning_rate", 3e-4))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    name = cfg.get("name", "adamw").lower()
    if name == "adam":
        betas = tuple(cfg.get("betas", (0.9, 0.999)))
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "adamw":
        betas = tuple(cfg.get("betas", (0.9, 0.999)))
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {name}")
