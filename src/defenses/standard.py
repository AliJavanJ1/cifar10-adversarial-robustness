"""Standard adversarial training (and clean baseline training when adv_ratio == 0)."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.attacks import AttackName, generate_adversarial


def train_standard(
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
    log_interval: int = 100,
) -> None:
    """Train with standard NLL loss on a configurable mix of adversarial and clean examples."""
    criterion = nn.NLLLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    for epoch in range(num_epochs):
        model.train()
        if hasattr(model, "enable_noise"):
            model.enable_noise = True

        running_loss = 0.0
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            num_adv = int(inputs.size(0) * adv_ratio)
            if num_adv > 0:
                adv_inputs = generate_adversarial(
                    model,
                    inputs[:num_adv],
                    labels[:num_adv],
                    attack=adv_attack,
                    eps=eps,
                    alpha=pgd_alpha,
                    num_steps=pgd_steps,
                    norm=pgd_norm,
                    eot_samples=eot_samples,
                    random_start=True,
                )
                model.train()
                if hasattr(model, "enable_noise"):
                    model.enable_noise = True

                if num_adv < inputs.size(0):
                    batch_inputs = torch.cat([adv_inputs, inputs[num_adv:]], dim=0)
                    batch_labels = torch.cat([labels[:num_adv], labels[num_adv:]], dim=0)
                else:
                    batch_inputs, batch_labels = adv_inputs, labels[:num_adv]
            else:
                batch_inputs, batch_labels = inputs, labels

            outputs = model(batch_inputs)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if step % log_interval == 0:
                print(
                    f"[Standard | Epoch {epoch + 1}/{num_epochs}, Step {step}/{len(train_loader)}] "
                    f"loss={running_loss / log_interval:.4f} lr={optimizer.param_groups[0]['lr']:.4f}"
                )
                running_loss = 0.0

        scheduler.step()
