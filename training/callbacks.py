"""Training callbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class EarlyStopping:
    patience: int = 5
    mode: str = "min"
    best_score: float = field(default_factory=lambda: float("-inf"))
    counter: int = 0
    stopped: bool = False

    def step(self, score: float) -> bool:
        improved = score > self.best_score if self.mode == "max" else score < self.best_score
        if improved:
            self.best_score = score
            self.counter = 0
            return False
        self.counter += 1
        if self.counter >= self.patience:
            self.stopped = True
            return True
        return False


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    metrics: dict[str, Any],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    history: list[dict[str, Any]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"model_state_dict": model.state_dict(), "metrics": metrics}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if history is not None:
        payload["history"] = history
    torch.save(payload, path)
