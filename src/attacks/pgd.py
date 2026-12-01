"""Projected Gradient Descent (PGD) attack for L-infinity and L2 threat models."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def pgd_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    num_steps: int = 10,
    norm: Literal["linf", "l2"] = "linf",
    random_start: bool = True,
) -> torch.Tensor:
    """Generate multi-step adversarial examples projected onto an L-inf or L2 ball."""
    if norm not in ("linf", "l2"):
        raise ValueError(f"Unsupported norm '{norm}'. Expected 'linf' or 'l2'.")

    was_training = model.training
    prev_noise = getattr(model, "enable_noise", True)

    model.eval()
    if hasattr(model, "enable_noise"):
        model.enable_noise = False

    ori_images = images.clone().detach()
    adv = ori_images.clone()

    if random_start:
        if norm == "linf":
            adv = torch.clamp(ori_images + torch.empty_like(ori_images).uniform_(-eps, eps), 0.0, 1.0)
        else:
            noise = torch.randn_like(ori_images)
            noise_norm = noise.view(noise.size(0), -1).norm(p=2, dim=1).view(-1, 1, 1, 1)
            radii = torch.rand(ori_images.size(0), 1, 1, 1, device=ori_images.device) * eps
            adv = torch.clamp(ori_images + noise / (noise_norm + 1e-10) * radii, 0.0, 1.0)

    for _ in range(num_steps):
        adv.requires_grad_(True)
        outputs = model(adv)
        loss = F.nll_loss(outputs, labels)
        grad = torch.autograd.grad(loss, adv, retain_graph=False, create_graph=False)[0]

        with torch.no_grad():
            if norm == "linf":
                adv = adv + alpha * grad.sign()
                delta = torch.clamp(adv - ori_images, min=-eps, max=eps)
            else:
                grad_norm = grad.view(grad.size(0), -1).norm(p=2, dim=1).view(-1, 1, 1, 1)
                adv = adv + alpha * (grad / (grad_norm + 1e-10))
                delta = adv - ori_images
                delta_norm = delta.view(delta.size(0), -1).norm(p=2, dim=1).view(-1, 1, 1, 1)
                factor = torch.clamp(eps / (delta_norm + 1e-10), max=1.0)
                delta = delta * factor
            adv = torch.clamp(ori_images + delta, 0.0, 1.0)
        adv = adv.detach()

    if hasattr(model, "enable_noise"):
        model.enable_noise = prev_noise
    if was_training:
        model.train()
    return adv
