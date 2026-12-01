"""Expectation over Transformation PGD (EOT-PGD) adaptive attack for randomized defenses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def eot_pgd_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    num_steps: int = 10,
    eot_samples: int = 8,
    random_start: bool = True,
) -> torch.Tensor:
    """Monte Carlo gradient-averaged PGD attack tailored for stochastic forward passes."""
    was_training = model.training
    prev_noise = getattr(model, "enable_noise", True)

    model.eval()
    if hasattr(model, "enable_noise"):
        model.enable_noise = True

    ori_images = images.clone().detach()
    adv = ori_images.clone()

    if random_start:
        adv = torch.clamp(ori_images + torch.empty_like(ori_images).uniform_(-eps, eps), 0.0, 1.0)

    for _ in range(num_steps):
        adv.requires_grad_(True)
        avg_grad = torch.zeros_like(adv)

        for k in range(eot_samples):
            outputs = model(adv)
            loss = F.nll_loss(outputs, labels)
            grad = torch.autograd.grad(
                loss,
                adv,
                retain_graph=(k < eot_samples - 1),
                create_graph=False,
            )[0]
            avg_grad += grad

        avg_grad /= float(eot_samples)

        with torch.no_grad():
            adv = adv + alpha * avg_grad.sign()
            delta = torch.clamp(adv - ori_images, min=-eps, max=eps)
            adv = torch.clamp(ori_images + delta, 0.0, 1.0)
        adv = adv.detach()

    if hasattr(model, "enable_noise"):
        model.enable_noise = prev_noise
    if was_training:
        model.train()
    return adv
