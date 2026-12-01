"""Fast CPU smoke tests verifying models, attacks, defenses, splits, and checkpoint loading."""

from __future__ import annotations

from pathlib import Path
import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.attacks import eot_pgd_attack, fgsm_attack, pgd_attack
from src.data import get_train_val_indices
from src.defenses import train_ard, train_standard, train_trades
from src.evaluation import evaluate_adversarial, evaluate_clean
from src.models import RobustResNet


class TinyNet(nn.Module):
    """Lightweight CNN for sub-second unit tests."""

    def __init__(self, noise_sigma: float = 0.0) -> None:
        super().__init__()
        self.noise_sigma = noise_sigma
        self.enable_noise = True
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 10),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        if self.noise_sigma > 0.0 and self.enable_noise:
            x = torch.clamp(x + torch.randn_like(x) * self.noise_sigma, 0.0, 1.0)
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.forward_logits(x), dim=1)


class SmokeTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.device = torch.device("cpu")
        self.images = torch.rand(4, 3, 32, 32)
        self.labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    def test_robust_resnet_forward_and_noise_toggle(self) -> None:
        model = RobustResNet(backbone="cifar_resnet18", noise_sigma=0.25)
        model.eval()
        model.enable_noise = False
        out1 = model(self.images)
        out2 = model(self.images)
        self.assertEqual(out1.shape, (4, 10))
        self.assertTrue(torch.allclose(out1, out2))

        model.enable_noise = True
        out3 = model(self.images)
        self.assertFalse(torch.allclose(out1, out3))

    def test_saved_trades_checkpoint_loads_cleanly(self) -> None:
        ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "trades_resnet18.pth"
        if not ckpt.exists():
            self.skipTest("Optional local TRADES checkpoint not present.")
        model = RobustResNet(backbone="cifar_resnet18")
        model.load(ckpt, device=self.device)
        model.eval()
        with torch.no_grad():
            out = model(self.images[:2])
        self.assertEqual(out.shape, (2, 10))
        self.assertTrue(torch.isfinite(out).all())

    def test_attack_bounds_and_ranges(self) -> None:
        model = TinyNet(noise_sigma=0.1)
        eps_linf = 8.0 / 255.0

        adv_fgsm = fgsm_attack(model, self.images, self.labels, eps=eps_linf)
        self.assertLessEqual((adv_fgsm - self.images).abs().max().item(), eps_linf + 1e-6)
        self.assertGreaterEqual(adv_fgsm.min().item(), 0.0)
        self.assertLessEqual(adv_fgsm.max().item(), 1.0)

        adv_pgd_inf = pgd_attack(
            model, self.images, self.labels, eps=eps_linf, alpha=2 / 255, num_steps=2, norm="linf"
        )
        self.assertLessEqual((adv_pgd_inf - self.images).abs().max().item(), eps_linf + 1e-6)

        eps_l2 = 0.5
        adv_pgd_l2 = pgd_attack(
            model, self.images, self.labels, eps=eps_l2, alpha=0.2, num_steps=2, norm="l2"
        )
        l2_norms = (adv_pgd_l2 - self.images).view(4, -1).norm(p=2, dim=1)
        self.assertLessEqual(l2_norms.max().item(), eps_l2 + 1e-5)

        adv_eot = eot_pgd_attack(
            model, self.images, self.labels, eps=eps_linf, alpha=2 / 255, num_steps=2, eot_samples=2
        )
        self.assertLessEqual((adv_eot - self.images).abs().max().item(), eps_linf + 1e-6)

    def test_seeded_split_is_deterministic_and_disjoint(self) -> None:
        train_a, val_a = get_train_val_indices(5000, valid_size=500, seed=42)
        train_b, val_b = get_train_val_indices(5000, valid_size=500, seed=42)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertEqual(len(set(train_a) & set(val_a)), 0)
        self.assertEqual(len(train_a) + len(val_a), 5000)

    def test_defenses_and_evaluation_one_step(self) -> None:
        loader = DataLoader(TensorDataset(self.images, self.labels), batch_size=2)

        m_std = TinyNet()
        train_standard(m_std, loader, self.device, num_epochs=1, pgd_steps=1, adv_ratio=0.5, log_interval=99)

        m_trades = TinyNet()
        train_trades(m_trades, loader, self.device, num_epochs=1, pgd_steps=1, adv_ratio=1.0, log_interval=99)

        m_student, m_teacher = TinyNet(), TinyNet()
        train_ard(
            m_student,
            loader,
            self.device,
            teacher=m_teacher,
            num_epochs=1,
            pgd_steps=1,
            adv_ratio=1.0,
            log_interval=99,
        )

        clean_acc = evaluate_clean(m_trades, loader, self.device)
        adv_acc = evaluate_adversarial(m_trades, loader, self.device, attack="fgsm", eps=8 / 255)
        self.assertTrue(0.0 <= clean_acc <= 100.0)
        self.assertTrue(0.0 <= adv_acc <= 100.0)


if __name__ == "__main__":
    unittest.main()
