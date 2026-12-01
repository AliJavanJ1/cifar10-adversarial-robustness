"""CIFAR-10 ResNet-18 architecture with built-in normalization and optional Gaussian noise."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


class BasicBlock(nn.Module):
    """Standard residual block with two 3x3 convolutions and an optional 1x1 shortcut."""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    """ResNet backbone adapted for 32x32 CIFAR-10 images (3x3 stride-1 stem, no maxpool)."""

    def __init__(
        self,
        block: type[BasicBlock],
        num_blocks: list[int],
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(
        self,
        block: type[BasicBlock],
        planes: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        return self.linear(out)


def resnet18_cifar(num_classes: int = 10) -> ResNet:
    """Build a CIFAR-10 adapted ResNet-18."""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


class RobustResNet(nn.Module):
    """Classifier wrapper with pixel-space Gaussian noise injection and internal normalization.

    Inputs are expected in pixel range [0, 1]. If `noise_sigma > 0` and `enable_noise` is True,
    Gaussian noise is injected in pixel space before CIFAR-10 channel normalization.
    Outputs are log-probabilities (`F.log_softmax`), compatible with `nn.NLLLoss`.
    """

    def __init__(
        self,
        backbone: Literal["cifar_resnet18", "imagenet_resnet18"] = "cifar_resnet18",
        noise_sigma: float = 0.0,
        num_classes: int = 10,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.noise_sigma = noise_sigma
        self.enable_noise = True

        mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
        self.register_buffer("cifar_mean", mean)
        self.register_buffer("cifar_std", std)

        if backbone == "cifar_resnet18":
            self.resnet: nn.Module = resnet18_cifar(num_classes=num_classes)
        elif backbone == "imagenet_resnet18":
            weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            model = tv_models.resnet18(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            self.resnet = model
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.cifar_mean) / self.cifar_std

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits after optional pixel-space noise injection and normalization."""
        if self.noise_sigma > 0.0 and self.enable_noise:
            noise = torch.randn_like(x) * self.noise_sigma
            x = torch.clamp(x + noise, 0.0, 1.0)
        x = self._normalize(x)
        return self.resnet(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.forward_logits(x), dim=1)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Save model state_dict, creating parent directories if needed."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), dest)

    def load(
        self,
        path: str | os.PathLike[str],
        device: torch.device | str | None = None,
    ) -> None:
        """Load model state_dict from disk."""
        map_loc = device if device is not None else "cpu"
        state_dict = torch.load(path, map_location=map_loc, weights_only=True)
        self.load_state_dict(state_dict)
