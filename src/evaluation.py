"""Natural and adversarial evaluation routines."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.attacks import AttackName, generate_adversarial


def evaluate_clean(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Compute clean (natural) top-1 accuracy (%) deterministically."""
    model.eval()
    prev_noise = getattr(model, "enable_noise", True)
    if hasattr(model, "enable_noise"):
        model.enable_noise = False

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    if hasattr(model, "enable_noise"):
        model.enable_noise = prev_noise
    return 100.0 * correct / max(1, total)


def evaluate_adversarial(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    attack: AttackName = "pgd",
    eps: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    num_steps: int = 10,
    norm: Literal["linf", "l2"] = "linf",
    eot_samples: int = 8,
    stochastic_eval: bool = False,
) -> float:
    """Compute robust top-1 accuracy (%) under FGSM, PGD (Linf/L2), or EOT-PGD."""
    model.eval()
    prev_noise = getattr(model, "enable_noise", True)

    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        adv_images = generate_adversarial(
            model,
            images,
            labels,
            attack=attack,
            eps=eps,
            alpha=alpha,
            num_steps=num_steps,
            norm=norm,
            eot_samples=eot_samples,
            random_start=True,
        )

        with torch.no_grad():
            if hasattr(model, "enable_noise"):
                model.enable_noise = stochastic_eval
            outputs = model(adv_images)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    if hasattr(model, "enable_noise"):
        model.enable_noise = prev_noise
    return 100.0 * correct / max(1, total)
