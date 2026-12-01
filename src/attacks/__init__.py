"""Adversarial attack dispatch and exports."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from .eot_pgd import eot_pgd_attack
from .fgsm import fgsm_attack
from .pgd import pgd_attack

AttackName = Literal["fgsm", "pgd", "eot_pgd"]


def generate_adversarial(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    attack: AttackName = "pgd",
    eps: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    num_steps: int = 10,
    norm: Literal["linf", "l2"] = "linf",
    eot_samples: int = 8,
    random_start: bool = True,
) -> torch.Tensor:
    """Unified helper to generate adversarial examples for any supported attack."""
    if attack == "fgsm":
        return fgsm_attack(model, images, labels, eps=eps)
    if attack == "pgd":
        return pgd_attack(
            model,
            images,
            labels,
            eps=eps,
            alpha=alpha,
            num_steps=num_steps,
            norm=norm,
            random_start=random_start,
        )
    if attack == "eot_pgd":
        return eot_pgd_attack(
            model,
            images,
            labels,
            eps=eps,
            alpha=alpha,
            num_steps=num_steps,
            eot_samples=eot_samples,
            random_start=random_start,
        )
    raise ValueError(f"Unknown attack '{attack}'. Choose from 'fgsm', 'pgd', 'eot_pgd'.")


__all__ = ["AttackName", "eot_pgd_attack", "fgsm_attack", "generate_adversarial", "pgd_attack"]
