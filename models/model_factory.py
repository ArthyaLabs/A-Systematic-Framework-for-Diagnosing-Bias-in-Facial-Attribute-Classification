"""Model factory for supported vision architectures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from models.efficientnet import TARGET_LAYER_ATTR as EFF_TARGET
from models.efficientnet import build_efficientnet_b0
from models.mobilenetv3 import TARGET_LAYER_ATTR as MOB_TARGET
from models.mobilenetv3 import build_mobilenet_v3_small
from models.resnet18 import TARGET_LAYER_ATTR as RES_TARGET
from models.resnet18 import build_resnet18
from models.swin import TARGET_LAYER_ATTR as SWIN_TARGET
from models.swin import build_swin_t

ARCHITECTURES = {
    "resnet18": build_resnet18,
    "efficientnet_b0": build_efficientnet_b0,
    "mobilenet_v3_small": build_mobilenet_v3_small,
    "swin_t": build_swin_t,
}

TARGET_LAYERS = {
    "resnet18": RES_TARGET,
    "efficientnet_b0": EFF_TARGET,
    "mobilenet_v3_small": MOB_TARGET,
    "swin_t": SWIN_TARGET,
}


def _validate_architecture(architecture: str) -> str:
    architecture = architecture.lower()
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{architecture}'. Choose from {list(ARCHITECTURES)}")
    return architecture


def _set_trainable(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad


def get_classifier(model: nn.Module, architecture: str) -> nn.Module:
    architecture = _validate_architecture(architecture)
    if architecture == "resnet18":
        return model.fc
    if architecture == "efficientnet_b0":
        return model.classifier
    if architecture == "mobilenet_v3_small":
        return model.classifier
    if architecture == "swin_t":
        return model.head
    raise ValueError(f"Unsupported architecture: {architecture}")


def freeze_backbone(model: nn.Module, architecture: str) -> nn.Module:
    _set_trainable(model, False)
    _set_trainable(get_classifier(model, architecture), True)
    return model


def _forward_resnet18_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


def _forward_efficientnet_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = model.features(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


def _forward_mobilenetv3_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = model.features(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


def _forward_swin_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = model.features(x)
    x = model.norm(x)
    x = model.permute(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


FEATURE_EXTRACTORS = {
    "resnet18": _forward_resnet18_features,
    "efficientnet_b0": _forward_efficientnet_features,
    "mobilenet_v3_small": _forward_mobilenetv3_features,
    "swin_t": _forward_swin_features,
}


@torch.no_grad()
def extract_features(model: nn.Module, architecture: str, x: torch.Tensor) -> torch.Tensor:
    architecture = _validate_architecture(architecture)
    was_training = model.training
    model.eval()
    features = FEATURE_EXTRACTORS[architecture](model, x)
    if was_training:
        model.train()
    return features


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state_dict, strict=strict)
    return model


def build_model(
    architecture: str,
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone_features: bool = False,
    checkpoint_path: str | Path | None = None,
    map_location: str | torch.device = "cpu",
) -> nn.Module:
    architecture = _validate_architecture(architecture)
    model = ARCHITECTURES[architecture](num_classes=num_classes, pretrained=pretrained)
    if freeze_backbone_features:
        freeze_backbone(model, architecture)
    if checkpoint_path is not None:
        load_checkpoint(model, checkpoint_path, map_location=map_location)
    return model


def get_model(
    model_name: str,
    *,
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone_features: bool = False,
    checkpoint_path: str | Path | None = None,
    map_location: str | torch.device = "cpu",
) -> nn.Module:
    return build_model(
        architecture=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone_features=freeze_backbone_features,
        checkpoint_path=checkpoint_path,
        map_location=map_location,
    )


def get_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    architecture = _validate_architecture(architecture)
    attr = TARGET_LAYERS[architecture]
    layer = model
    for part in attr.split("."):
        layer = getattr(layer, part)
    return layer


def get_model_info(model_name: str) -> dict[str, Any]:
    model_name = _validate_architecture(model_name)
    return {
        "name": model_name,
        "target_layer_attr": TARGET_LAYERS[model_name],
        "supports_pretrained_imagenet": True,
        "num_output_classes": 2,
    }
