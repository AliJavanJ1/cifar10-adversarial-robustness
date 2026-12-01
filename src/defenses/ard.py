"""Adversarial Robust Distillation (ARD) from a frozen RobustBench teacher."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from src.attacks import AttackName, generate_adversarial


def load_robustbench_teacher(
    model_name: str = "Wang2023Better_WRN-28-10",
    dataset: str = "cifar10",
    threat_model: str = "Linf",
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load and freeze a pretrained robust teacher from RobustBench."""
    try:
        from robustbench.utils import load_model
    except ImportError as exc:
        raise ImportError(
            "Adversarial Robust Distillation requires 'robustbench'. "
            "Install it via: pip install 'git+https://github.com/RobustBench/robustbench.git'"
        ) from exc

    teacher = load_model(model_name=model_name, dataset=dataset, threat_model=threat_model)
    teacher = teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    return teacher


def train_ard(
    student: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    teacher: nn.Module | None = None,
    teacher_name: str = "Wang2023Better_WRN-28-10",
    num_epochs: int = 150,
    lr: float = 0.2,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    adv_attack: AttackName = "pgd",
    eps: float = 8.0 / 255.0,
    pgd_alpha: float = 2.0 / 255.0,
    pgd_steps: int = 10,
    pgd_norm: Literal["linf", "l2"] = "linf",
    adv_ratio: float = 1.0,
    eot_samples: int = 8,
    temperature: float = 3.0,
    ard_alpha: float = 1.0,
    grad_clip_norm: float = 1.0,
    log_interval: int = 20,
) -> None:
    """Distill adversarial robustness from a frozen SOTA teacher into a lightweight student.

    Minimizes:
        (1 - ard_alpha) * CE(student(x), y) + ard_alpha * T^2 * KL(sigma(z_s / T) || sigma(z_t / T))
    """
    if teacher is None:
        teacher = load_robustbench_teacher(model_name=teacher_name, device=device)
    else:
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False

    criterion_ce = nn.NLLLoss()
    criterion_kl = nn.KLDivLoss(reduction="batchmean")
    optimizer = optim.SGD(student.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    for epoch in range(num_epochs):
        student.train()
        if hasattr(student, "enable_noise"):
            student.enable_noise = True

        running_loss = 0.0
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            num_adv = int(inputs.size(0) * adv_ratio)
            if num_adv > 0:
                adv_inputs = generate_adversarial(
                    student,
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
                student.train()
                if hasattr(student, "enable_noise"):
                    student.enable_noise = True

                if num_adv < inputs.size(0):
                    batch_inputs = torch.cat([adv_inputs, inputs[num_adv:]], dim=0)
                    batch_labels = torch.cat([labels[:num_adv], labels[num_adv:]], dim=0)
                else:
                    batch_inputs, batch_labels = adv_inputs, labels[:num_adv]
            else:
                batch_inputs, batch_labels = inputs, labels

            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if use_amp
                else nullcontext()
            )
            with amp_ctx:
                with torch.no_grad():
                    teacher_logits = teacher(batch_inputs)
                if hasattr(student, "forward_logits"):
                    student_logits = student.forward_logits(batch_inputs)
                else:
                    student_logits = student(batch_inputs)

                loss_kl = criterion_kl(
                    F.log_softmax(student_logits / temperature, dim=1),
                    F.softmax(teacher_logits / temperature, dim=1),
                ) * (temperature * temperature)

                if ard_alpha < 1.0:
                    loss_ce = criterion_ce(F.log_softmax(student_logits, dim=1), batch_labels)
                    loss = (1.0 - ard_alpha) * loss_ce + ard_alpha * loss_kl
                else:
                    loss = loss_kl

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

            running_loss += loss.item()
            if step % log_interval == 0:
                print(
                    f"[ARD | Epoch {epoch + 1}/{num_epochs}, Step {step}/{len(train_loader)}] "
                    f"loss={running_loss / log_interval:.4f} lr={optimizer.param_groups[0]['lr']:.4f}"
                )
                running_loss = 0.0

        scheduler.step()
