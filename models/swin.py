"""Swin Transformer Tiny binary gender classifier."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import Swin_T_Weights, swin_t


def build_swin_t(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    weights = Swin_T_Weights.DEFAULT if pretrained else None
    model = swin_t(weights=weights)
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model


TARGET_LAYER_ATTR = "features"
