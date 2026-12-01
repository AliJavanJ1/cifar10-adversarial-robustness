#!/usr/bin/env python3
"""Benchmark a trained checkpoint across Clean, FGSM, PGD (Linf/L2), and EOT-PGD."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import get_cifar10_loaders
from src.evaluation import evaluate_adversarial, evaluate_clean
from src.models import RobustResNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a CIFAR-10 model's robustness.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/trades_resnet18.pth",
        help="Path to saved model weights.",
    )
    parser.add_argument(
        "--backbone",
        choices=["cifar_resnet18", "imagenet_resnet18"],
        default="cifar_resnet18",
        help="Model architecture matching the checkpoint.",
    )
    parser.add_argument("--noise-sigma", type=float, default=0.0, help="Gaussian noise stddev.")
    parser.add_argument("--data-dir", type=str, default="./data", help="CIFAR-10 directory.")
    parser.add_argument("--valid-size", type=int, default=1024, help="Validation set size.")
    parser.add_argument("--batch-size", type=int, default=128, help="Evaluation batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Validation split seed.")
    parser.add_argument(
        "--suite",
        nargs="+",
        choices=["clean", "fgsm", "pgd10_linf", "pgd20_linf", "pgd10_l2", "eot_pgd10"],
        default=["clean", "pgd10_linf", "pgd20_linf", "pgd10_l2"],
        help="Evaluation benchmarks to run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RobustResNet(backbone=args.backbone, noise_sigma=args.noise_sigma).to(device)
    model.load(args.checkpoint, device=device)
    print(f"Loaded '{args.checkpoint}' on {device} (noise_sigma={args.noise_sigma})")

    _, valid_loader = get_cifar10_loaders(
        data_dir=args.data_dir,
        valid_size=args.valid_size,
        eval_batch_size=args.batch_size,
        seed=args.seed,
    )

    results: list[tuple[str, str, float]] = []
    for item in args.suite:
        if item == "clean":
            acc = evaluate_clean(model, valid_loader, device)
            results.append(("Clean", "-", acc))
        elif item == "fgsm":
            acc = evaluate_adversarial(model, valid_loader, device, attack="fgsm", eps=8 / 255)
            results.append(("FGSM", "Linf, eps=8/255", acc))
        elif item == "pgd10_linf":
            acc = evaluate_adversarial(
                model, valid_loader, device, attack="pgd", eps=8 / 255, alpha=2 / 255, num_steps=10, norm="linf"
            )
            results.append(("PGD-10", "Linf, eps=8/255", acc))
        elif item == "pgd20_linf":
            acc = evaluate_adversarial(
                model, valid_loader, device, attack="pgd", eps=8 / 255, alpha=2 / 255, num_steps=20, norm="linf"
            )
            results.append(("PGD-20", "Linf, eps=8/255", acc))
        elif item == "pgd10_l2":
            acc = evaluate_adversarial(
                model, valid_loader, device, attack="pgd", eps=0.5, alpha=0.1, num_steps=10, norm="l2"
            )
            results.append(("PGD-10", "L2, eps=0.5", acc))
        elif item == "eot_pgd10":
            acc = evaluate_adversarial(
                model,
                valid_loader,
                device,
                attack="eot_pgd",
                eps=8 / 255,
                alpha=2 / 255,
                num_steps=10,
                eot_samples=8,
            )
            results.append(("EOT-PGD-10", f"Linf, eps=8/255, sigma={args.noise_sigma}", acc))

    print("\n| Benchmark | Parameters | Accuracy |")
    print("| :--- | :--- | :---: |")
    for name, params, acc in results:
        print(f"| {name} | {params} | {acc:.2f}% |")


if __name__ == "__main__":
    main()
