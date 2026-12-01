"""CIFAR-10 dataset helpers with deterministic, leakage-free train/validation splitting."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
import torchvision
import torchvision.transforms as transforms


def get_train_val_indices(
    dataset_len: int,
    valid_size: int = 1024,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Return disjoint, deterministically shuffled (train_idx, valid_idx) index lists."""
    if not 0 < valid_size < dataset_len:
        raise ValueError(f"valid_size ({valid_size}) must be between 1 and {dataset_len - 1}.")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(dataset_len).tolist()
    valid_idx = indices[:valid_size]
    train_idx = indices[valid_size:]
    return train_idx, valid_idx


def get_cifar10_loaders(
    data_dir: str = "./data",
    valid_size: int = 1024,
    batch_size: int = 128,
    eval_batch_size: int = 128,
    num_workers: int = 2,
    seed: int = 42,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Build CIFAR-10 train (augmented) and validation (clean) DataLoaders."""
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    eval_transform = transforms.ToTensor()

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=download, transform=train_transform
    )
    valid_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=download, transform=eval_transform
    )

    train_idx, valid_idx = get_train_val_indices(len(train_dataset), valid_size=valid_size, seed=seed)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        sampler=SubsetRandomSampler(train_idx),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    valid_loader = DataLoader(
        valid_dataset,
        sampler=SubsetRandomSampler(valid_idx),
        batch_size=eval_batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, valid_loader
