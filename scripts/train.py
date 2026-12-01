#!/usr/bin/env python3
"""Unified training CLI for clean baseline, standard AT, TRADES, and ARD on CIFAR-10."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import get_cifar10_loaders
from src.defenses import train_ard, train_standard, train_trades
from src.evaluation import evaluate_adversarial, evaluate_clean
from src.models import RobustResNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a robust CIFAR-10 classifier.")
    parser.add_argument(
        "--defense",
        choices=["clean", "standard", "trades", "ard"],
        default="trades",
        help="Training defense strategy (default: trades).",
    )
    parser.add_argument(
        "--backbone",
        choices=["cifar_resnet18", "imagenet_resnet18"],
        default="cifar_resnet18",
        help="Student/model architecture.",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use ImageNet-1K pretrained weights (only for imagenet_resnet18).",
    )
    parser.add_argument("--noise-sigma", type=float, default=0.0, help="Gaussian noise stddev.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=0.1, help="Initial SGD learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Validation split seed.")
    parser.add_argument("--valid-size", type=int, default=1024, help="Validation set size.")
    parser.add_argument("--data-dir", type=str, default="./data", help="CIFAR-10 directory.")
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/model.pth",
        help="Output path for trained weights.",
    )

    # Attack / defense hyperparameters
    parser.add_argument(
        "--adv-attack",
        choices=["fgsm", "pgd", "eot_pgd"],
        default="pgd",
        help="Inner attack used during adversarial training.",
    )
    parser.add_argument("--eps", type=float, default=8.0 / 255.0, help="Perturbation budget.")
    parser.add_argument("--pgd-alpha", type=float, default=2.0 / 255.0, help="PGD step size.")
    parser.add_argument("--pgd-steps", type=int, default=10, help="PGD iterations.")
    parser.add_argument("--norm", choices=["linf", "l2"], default="linf", help="PGD threat norm.")
    parser.add_argument("--adv-ratio", type=float, default=1.0, help="Adversarial batch fraction.")
    parser.add_argument("--eot-samples", type=int, default=8, help="EOT Monte Carlo samples.")
    parser.add_argument("--trades-beta", type=float, default=6.0, help="TRADES KL weight.")
    parser.add_argument("--ard-temp", type=float, default=3.0, help="ARD softmax temperature.")
    parser.add_argument("--ard-alpha", type=float, default=1.0, help="ARD KL vs CE weight.")
    parser.add_argument(
        "--teacher-name",
        type=str,
        default="Wang2023Better_WRN-28-10",
        help="RobustBench teacher model name for ARD.",
    )
    parser.add_argument(
        "--eval-after-train",
        action="store_true",
        help="Run clean and PGD-10 validation evaluation after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Defense: {args.defense} | Backbone: {args.backbone}")

    train_loader, valid_loader = get_cifar10_loaders(
        data_dir=args.data_dir,
        valid_size=args.valid_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = RobustResNet(
        backbone=args.backbone,
        noise_sigma=args.noise_sigma,
        pretrained=args.pretrained,
    ).to(device)

    if args.defense == "clean":
        train_standard(
            model,
            train_loader,
            device=device,
            num_epochs=args.epochs,
            lr=args.lr,
            adv_ratio=0.0,
        )
    elif args.defense == "standard":
        train_standard(
            model,
            train_loader,
            device=device,
            num_epochs=args.epochs,
            lr=args.lr,
            adv_attack=args.adv_attack,
            eps=args.eps,
            pgd_alpha=args.pgd_alpha,
            pgd_steps=args.pgd_steps,
            pgd_norm=args.norm,
            adv_ratio=args.adv_ratio,
            eot_samples=args.eot_samples,
        )
    elif args.defense == "trades":
        train_trades(
            model,
            train_loader,
            device=device,
            num_epochs=args.epochs,
            lr=args.lr,
            adv_attack=args.adv_attack,
            eps=args.eps,
            pgd_alpha=args.pgd_alpha,
            pgd_steps=args.pgd_steps,
            pgd_norm=args.norm,
            adv_ratio=args.adv_ratio,
            eot_samples=args.eot_samples,
            trades_beta=args.trades_beta,
        )
    elif args.defense == "ard":
        train_ard(
            model,
            train_loader,
            device=device,
            teacher_name=args.teacher_name,
            num_epochs=args.epochs,
            lr=args.lr,
            adv_attack=args.adv_attack,
            eps=args.eps,
            pgd_alpha=args.pgd_alpha,
            pgd_steps=args.pgd_steps,
            pgd_norm=args.norm,
            adv_ratio=args.adv_ratio,
            eot_samples=args.eot_samples,
            temperature=args.ard_temp,
            ard_alpha=args.ard_alpha,
        )

    model.save(args.output)
    print(f"Saved checkpoint to {args.output}")

    if args.eval_after_train:
        clean_acc = evaluate_clean(model, valid_loader, device)
        pgd_acc = evaluate_adversarial(
            model,
            valid_loader,
            device,
            attack="pgd",
            eps=args.eps,
            alpha=args.pgd_alpha,
            num_steps=args.pgd_steps,
            norm=args.norm,
        )
        print(f"Validation Clean Accuracy: {clean_acc:.2f}%")
        print(f"Validation PGD-{args.pgd_steps} ({args.norm}) Accuracy: {pgd_acc:.2f}%")


if __name__ == "__main__":
    main()
