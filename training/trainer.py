"""Generic training utilities and Trainer class."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from configs import resolve_device
from models.model_factory import build_model
from training.callbacks import EarlyStopping, save_checkpoint
from training.losses import build_loss
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler


def _prepare_targets(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 1 or logits.shape[-1] == 1:
        return labels.float().view(-1, 1)
    one_hot = torch.nn.functional.one_hot(labels.long(), num_classes=logits.shape[-1])
    return one_hot.float()


def _predictions_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 1 or logits.shape[-1] == 1:
        return (torch.sigmoid(logits.view(-1)) >= 0.5).long()
    return torch.argmax(logits, dim=1).long()


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        *,
        device: str,
        output_dir: str | Path,
        config: dict[str, Any],
        architecture: str,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.architecture = architecture

        train_cfg = config.get("training", config)
        self.epochs = int(train_cfg.get("max_epochs", train_cfg.get("epochs", 100)))
        self.validate_every = int(train_cfg.get("validate_every", 1))
        self.gradient_clip_norm = float(train_cfg.get("gradient_clip_norm", 1.0))
        self.mixed_precision = bool(train_cfg.get("mixed_precision", True))
        self.monitor = str(train_cfg.get("monitor", "macro_f1"))
        self.mode = str(train_cfg.get("mode", "max"))

        self.criterion = build_loss(config.get("loss", {}).get("name", "bce"))
        self.optimizer = build_optimizer(self.model, {**train_cfg, **config.get("optimizer", {})})
        self.scheduler = build_scheduler(self.optimizer, config.get("scheduler", {}), self.epochs)
        self.early_stopping = EarlyStopping(
            patience=int(train_cfg.get("early_stopping_patience", 10)),
            mode=self.mode,
        )

        amp_enabled = self.mixed_precision and device.startswith("cuda")
        self.scaler = GradScaler("cuda", enabled=amp_enabled)
        log_root = Path(train_cfg.get("log_dir", "runs")) / architecture
        self.writer = SummaryWriter(log_dir=str(log_root))
        self.best_checkpoint_path = self.output_dir / "best.pt"
        self.last_checkpoint_path = self.output_dir / "last.pt"
        self.history_path = self.output_dir / "training_history.json"
        self.history: list[dict[str, Any]] = []
        self.best_metric = float("-inf") if self.mode == "max" else float("inf")

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=self.scaler.is_enabled()):
                logits = self.model(images)
                loss = self.criterion(logits, _prepare_targets(logits, labels))

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if self.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            global_step = epoch * max(len(self.train_loader), 1) + batch_idx
            self.writer.add_scalar("train/batch_loss", float(loss.item()), global_step)

        return {"loss": total_loss / max(total_samples, 1)}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_true: list[int] = []
        all_pred: list[int] = []

        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            with autocast(device_type="cuda", enabled=self.scaler.is_enabled()):
                logits = self.model(images)
                loss = self.criterion(logits, _prepare_targets(logits, labels))

            preds = _predictions_from_logits(logits)
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

        macro_f1 = float(f1_score(all_true, all_pred, average="macro", zero_division=0))
        return {
            "loss": total_loss / max(total_samples, 1),
            "macro_f1": macro_f1,
        }

    def _save_history(self) -> None:
        self.history_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")

    def _save_checkpoint(self, path: Path, epoch: int, metrics: dict[str, float]) -> None:
        save_checkpoint(
            path,
            self.model,
            {"epoch": epoch, **metrics, "architecture": self.architecture},
            optimizer=self.optimizer,
            scaler=self.scaler,
            history=self.history,
        )

    def fit(self) -> dict[str, Any]:
        for epoch in range(self.epochs):
            train_metrics = self._train_epoch(epoch)
            metrics: dict[str, Any] = {"epoch": epoch, "train_loss": train_metrics["loss"]}

            if (epoch + 1) % self.validate_every == 0:
                val_metrics = self.validate()
                metrics["val_loss"] = val_metrics["loss"]
                metrics["macro_f1"] = val_metrics["macro_f1"]

                self.writer.add_scalar("val/loss", val_metrics["loss"], epoch)
                self.writer.add_scalar("val/macro_f1", val_metrics["macro_f1"], epoch)

                current_metric = float(val_metrics[self.monitor])
                improved = current_metric > self.best_metric if self.mode == "max" else current_metric < self.best_metric
                if improved:
                    self.best_metric = current_metric
                    self._save_checkpoint(self.best_checkpoint_path, epoch, metrics)
                if self.early_stopping.step(current_metric):
                    self.history.append(metrics)
                    self._save_checkpoint(self.last_checkpoint_path, epoch, metrics)
                    self._save_history()
                    break

                if self.scheduler is not None:
                    self.scheduler.step()

            self.writer.add_scalar("train/epoch_loss", train_metrics["loss"], epoch)
            metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
            self.history.append(metrics)
            self._save_checkpoint(self.last_checkpoint_path, epoch, metrics)
            self._save_history()

        self.writer.flush()
        self.writer.close()

        if self.best_checkpoint_path.exists():
            state = torch.load(self.best_checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state["model_state_dict"])

        return {
            "history": self.history,
            "best_metric": self.best_metric,
            "checkpoint": str(self.best_checkpoint_path),
            "best_checkpoint": str(self.best_checkpoint_path),
            "last_checkpoint": str(self.last_checkpoint_path),
            "history_path": str(self.history_path),
        }


def train_model(
    cfg: dict[str, Any],
    loaders: dict[str, DataLoader],
    architecture: str,
    output_dir: str | Path,
) -> tuple[nn.Module, dict[str, Any]]:
    device = resolve_device(cfg.get("device", "auto"))
    train_cfg = cfg.get("training", cfg)
    model = build_model(architecture).to(device)
    trainer = Trainer(
        model,
        loaders["train"],
        loaders["val"],
        device=device,
        output_dir=output_dir,
        config=cfg,
        architecture=architecture,
    )
    info = trainer.fit()
    return trainer.model, info
