"""Fast Gradient Sign Method (FGSM) attack."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def fgsm_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 8.0 / 255.0,
) -> torch.Tensor:
    """Generate single-step L-infinity adversarial examples via FGSM."""
    was_training = model.training
    prev_noise = getattr(model, "enable_noise", True)

    model.eval()
    if hasattr(model, "enable_noise"):
        model.enable_noise = False

    perturbed = images.clone().detach().requires_grad_(True)
    outputs = model(perturbed)
    loss = F.nll_loss(outputs, labels)
    grad = torch.autograd.grad(loss, perturbed, retain_graph=False, create_graph=False)[0]

    adv = torch.clamp(perturbed + eps * grad.sign(), 0.0, 1.0).detach()

    if hasattr(model, "enable_noise"):
        model.enable_noise = prev_noise
    if was_training:
        model.train()
    return adv
