# Adversarial Robustness on CIFAR-10

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Dataset: CIFAR-10](https://img.shields.io/badge/Dataset-CIFAR--10-0d9488)
![License: MIT](https://img.shields.io/badge/License-MIT-64748b)

A modular PyTorch implementation and experimental study of **gradient-based adversarial attacks** (FGSM, PGD ℓ∞/ℓ2, EOT-PGD) and **defense mechanisms** (Standard Adversarial Training, TRADES, Gaussian Randomized Smoothing, and Adversarial Robust Distillation) on CIFAR-10.

> Originally developed for the **Data Science Lab** (Master IASD — Université Paris Dauphine–PSL) by **Team Attack on Pixels**. Full mathematical formulation and analysis are available in the [Project Report](docs/report.pdf) and [Presentation Slides](docs/slides.pdf).

---

## Results Showcase

<p align="center">
  <img src="docs/assets/model_evolution.svg" alt="Model Evolution on CIFAR-10" width="840"/>
</p>

### 1. Defense Progression (CIFAR-10 ResNet-18)

| Model Version | Natural Acc | PGD-10 (ℓ∞, ε = 8/255) | PGD-20 (ℓ∞, ε = 8/255) | PGD-10 (ℓ2, ε = 0.5) | Evaluation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | 37.50% | 6.00% | — | 25.11% | Platform test |
| Standard Adversarial Training | 75.00% | 44.15% | — | 52.87% | Platform test |
| **TRADES (Final Version, β = 6.0)** | **87.30%** | **47.17%** | **45.61%** | **61.43%** | Local val (1,024) |

* **Randomized Defense (Gaussian Noise Injection, σ = 0.25 at inference)**: Achieved **81.74%** accuracy under adaptive **EOT-PGD-10** (`ε = 8/255`, 8 Monte Carlo samples).

### 2. Adversarial Robust Distillation (ARD)

Distilling robustness from a frozen SOTA `Wang2023Better_WRN-28-10` teacher into a lightweight ImageNet-initialized `ResNet-18` student (150 epochs, temperature `T = 3.0`):

<p align="center">
  <img src="docs/assets/ard_comparison.svg" alt="ARD Teacher vs Student Comparison" width="840"/>
</p>

| Metric | Teacher (WRN-28-10 SOTA) | Student (ResNet-18 ARD) |
| :--- | :---: | :---: |
| **Natural Accuracy** | **95.02%** | **76.95%** |
| PGD-20 (ℓ∞, ε = 8/255) | 74.51% | 34.47% |
| PGD-10 (ℓ2, ε = 0.5) | 81.05% | 57.91% |
| EOT-PGD-10 (8 samples) | 92.19% | 54.00% |

---

## Implemented Methods

### Adversarial Attacks (`src/attacks/`)
* **FGSM** (`fgsm.py`) — Single-step ℓ∞ perturbation along `sign(∇x L(x, y))`.
* **PGD** (`pgd.py`) — Multi-step iterative attack with random start, supporting both **ℓ∞** (box clipping) and **ℓ2** (ball projection) threat models.
* **EOT-PGD** (`eot_pgd.py`) — Expectation over Transformation PGD that averages gradients across `N` stochastic forward passes to evaluate randomized defenses without falling for gradient obfuscation.

### Defenses (`src/defenses/` & `src/models/`)
* **Standard Adversarial Training** (`standard.py`) — Trains on a configurable mix (`--adv-ratio`) of clean and PGD/FGSM adversarial examples.
* **TRADES** (`trades.py`) — Optimizes clean cross-entropy plus `β · D_KL(f(x_adv) ‖ f(x_clean).detach())` with a linear ε warm-up over the first 30% of epochs.
* **Randomized Defense** (`resnet.py`) — Pixel-space Gaussian noise injection `clip(x + N(0, σ²I), 0, 1)` applied prior to CIFAR-10 channel normalization, cleanly toggled between stochastic training/EOT and deterministic evaluation.
* **Adversarial Robust Distillation** (`ard.py`) — Transfers robust decision boundaries from a frozen RobustBench teacher (`Wang2023Better_WRN-28-10`) using temperature-scaled KL divergence, mixed precision (AMP), and gradient clipping.

---

## Quickstart

### Installation

```bash
git clone https://github.com/<your-username>/cifar10-adversarial-robustness.git
cd cifar10-adversarial-robustness
pip install -r requirements.txt

# Optional: install RobustBench if you want to run ARD distillation
pip install "git+https://github.com/RobustBench/robustbench.git"
```

### Training

```bash
# 1. Train CIFAR-10 ResNet-18 with TRADES (default: PGD-10 Linf, beta=6.0, 100 epochs)
python scripts/train.py --defense trades --epochs 100 --trades-beta 6.0 --output checkpoints/trades_resnet18.pth --eval-after-train

# 2. Train with Standard Adversarial Training (50/50 clean-adversarial mix)
python scripts/train.py --defense standard --adv-attack pgd --adv-ratio 0.5 --epochs 100 --output checkpoints/std_at.pth

# 3. Train with Adversarial Robust Distillation (WRN-28-10 -> ResNet-18)
python scripts/train.py --defense ard --backbone imagenet_resnet18 --pretrained --epochs 150 --lr 0.2 --batch-size 256 --output checkpoints/ard_resnet18.pth
```

### Evaluation

```bash
# Run Clean + PGD-10 (Linf) + PGD-20 (Linf) + PGD-10 (L2) benchmark suite
python scripts/evaluate.py --checkpoint checkpoints/trades_resnet18.pth

# Evaluate randomized defense under adaptive EOT-PGD
python scripts/evaluate.py --checkpoint checkpoints/trades_resnet18.pth --noise-sigma 0.25 --suite clean eot_pgd10
```

> **Pretrained Weights**: Download `trades_resnet18.pth` from the [GitHub Releases](../../releases) page and place it in `checkpoints/`.

### Running Smoke Tests

```bash
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
cifar10-adversarial-robustness/
├── docs/
│   ├── report.pdf            # Full LaTeX technical report
│   ├── slides.pdf            # Project presentation deck
│   └── assets/               # Vector benchmark charts
├── src/
│   ├── models/resnet.py      # CIFAR-10 ResNet-18 + internal normalization & noise injection
│   ├── attacks/              # FGSM, PGD (Linf/L2), and EOT-PGD
│   ├── defenses/             # Standard AT, TRADES, and ARD
│   ├── data.py               # Seeded, leakage-free CIFAR-10 split
│   └── evaluation.py         # Clean & adversarial evaluation routines
├── scripts/
│   ├── train.py              # Unified training CLI
│   ├── evaluate.py           # Benchmark evaluation CLI
│   └── generate_charts.py    # Regenerates README SVG figures
└── tests/
    └── test_smoke.py         # Fast CPU sanity tests
```

---

## Key Takeaways

1. **Accuracy–Robustness Trade-off**: TRADES (`β = 6.0`) with an ε warm-up significantly outperforms naive adversarial training on both clean accuracy (87.30%) and PGD robustness (47.17% ℓ∞ / 61.43% ℓ2).
2. **Validation Integrity**: A deterministic, seeded, non-overlapping split (`src/data.py`) eliminated early validation leakage and produced reliable robustness metrics.
3. **Adaptive Evaluation Matters**: Randomized noise defenses must be stress-tested with EOT-PGD rather than standard PGD to verify genuine boundary smoothing instead of gradient masking.
4. **Efficient Knowledge Transfer**: ARD enables a compact ResNet-18 student to inherit strong robustness from a WideResNet-28-10 teacher at a fraction of the training cost.

---

## Credits & References

**Authors (Team Attack on Pixels)**: Ali Javani, Seyedehzeinab Pishbin, Ibtissam Fatma Chouchou — *Master IASD, Université Paris Dauphine–PSL (2025–2026)*.

* Goodfellow et al. (2015) — *Explaining and Harnessing Adversarial Examples* (FGSM)
* Madry et al. (2018) — *Towards Deep Learning Models Resistant to Adversarial Attacks* (PGD)
* Athalye et al. (2018) — *Obfuscated Gradients Give a False Sense of Security* (EOT)
* Zhang et al. (2019) — *Theoretically Principled Trade-off between Robustness and Accuracy* (TRADES)
* Cohen et al. (2019) — *Certified Adversarial Robustness via Randomized Smoothing*
* Goldblum et al. (2019) — *Adversarially Robust Distillation* (ARD)
* Wang et al. (2023) — *Better Diffusion Models Further Improve Adversarial Training* (WRN-28-10 Teacher)
