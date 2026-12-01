"""TRADES (TRadeoff-inspired Adversarial DEfense via Surrogate-loss) training."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.attacks import AttackName, generate_adversarial


def train_trades(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 100,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    adv_attack: AttackName = "pgd",
    eps: float = 8.0 / 255.0,
    pgd_alpha: float = 2.0 / 255.0,
    pgd_steps: int = 10,
    pgd_norm: Literal["linf", "l2"] = "linf",
    adv_ratio: float = 1.0,
    eot_samples: int = 8,
    trades_beta: float = 6.0,
    warmup_fraction: float = 0.3,
    log_interval: int = 100,
) -> None:
    """Train with TRADES loss: L_CE(clean) + beta * KL(f(x_adv) || f(x_clean).detach()).

    Applies a linear epsilon and step-size warm-up over the first `warmup_fraction` of epochs
    to stabilize early optimization.
    """
    criterion_nat = nn.NLLLoss()
    criterion_kl = nn.KLDivLoss(reduction="batchmean")
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    for epoch in range(num_epochs):
        model.train()
        if hasattr(model, "enable_noise"):
            model.enable_noise = True

        warmup_epochs = max(1.0, warmup_fraction * num_epochs)
        scale = min(1.0, (epoch + 1) / warmup_epochs)
        eps_epoch = eps * scale
        alpha_epoch = pgd_alpha * scale

        running_loss = 0.0
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            num_adv = int(inputs.size(0) * adv_ratio)
            adv_inputs = None
            if num_adv > 0 and eps_epoch > 0.0:
                adv_inputs = generate_adversarial(
                    model,
                    inputs[:num_adv],
                    labels[:num_adv],
                    attack=adv_attack,
                    eps=eps_epoch,
                    alpha=alpha_epoch,
                    num_steps=pgd_steps,
                    norm=pgd_norm,
                    eot_samples=eot_samples,
                    random_start=True,
                )
                model.train()
                if hasattr(model, "enable_noise"):
                    model.enable_noise = True

            outputs_clean = model(inputs)
            loss_natural = criterion_nat(outputs_clean, labels)

            if adv_inputs is not None:
                adv_log_probs = model(adv_inputs)
                with torch.no_grad():
                    clean_probs = torch.exp(outputs_clean[:num_adv])
                loss_robust = criterion_kl(adv_log_probs, clean_probs)
                loss = loss_natural + trades_beta * loss_robust
            else:
                loss = loss_natural

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if step % log_interval == 0:
                print(
                    f"[TRADES | Epoch {epoch + 1}/{num_epochs}, Step {step}/{len(train_loader)}] "
                    f"loss={running_loss / log_interval:.4f} eps={eps_epoch:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.4f}"
                )
                running_loss = 0.0

        scheduler.step()
