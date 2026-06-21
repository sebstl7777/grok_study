"""
CIFAR-100 with Controlled Label Noise

20% uniform random noise: for each training example independently,
with probability p_noise, replace the true label with a uniformly
random class (possibly the same class, so effective noise ≈ 20% × 99/100).

This mirrors the classic "noisy labels" grokking setup where the model
must first memorize (including wrong labels) before discovering the
true underlying structure — a real-world analogue of modular addition grokking.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)


def get_transforms(train: bool, augment: bool = True):
    if train and augment:
        return T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.RandAugment(num_ops=2, magnitude=9),
            T.ToTensor(),
            T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])
    return T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])


class NoisyLabelDataset(Dataset):
    """CIFAR-100 with a fixed fraction of labels randomly flipped.

    noise_seed controls the noise injection so experiments are reproducible.
    The 'clean_labels' attribute always holds the original labels for
    computing true (clean) test accuracy during training.
    """

    def __init__(self, base_dataset: torchvision.datasets.CIFAR100,
                 p_noise: float = 0.0,
                 num_classes: int = 100,
                 noise_seed: int = 42):
        self.dataset     = base_dataset
        self.p_noise     = p_noise
        self.num_classes = num_classes
        self.clean_labels = np.array(base_dataset.targets)
        self.noisy_labels = self.clean_labels.copy()

        if p_noise > 0:
            rng = np.random.default_rng(noise_seed)
            n   = len(self.clean_labels)
            flip_mask = rng.random(n) < p_noise
            random_labels = rng.integers(0, num_classes, size=n)
            self.noisy_labels[flip_mask] = random_labels[flip_mask]

        noise_rate = (self.noisy_labels != self.clean_labels).mean()
        print(f"[NoisyLabelDataset] p_noise={p_noise:.0%}  "
              f"actual_flip_rate={noise_rate:.3%}  n={len(self.clean_labels)}")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        img, _ = self.dataset[idx]
        return img, int(self.noisy_labels[idx])


def make_cifar100_loaders(
    data_root:   str   = "./data",
    p_noise:     float = 0.20,
    batch_size:  int   = 256,
    num_workers: int   = 4,
    noise_seed:  int   = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, clean_train_loader, test_loader).

    train_loader:       noisy labels, with augmentation
    clean_train_loader: original labels, no augmentation (for clean acc monitoring)
    test_loader:        original labels, no augmentation
    """
    train_base = torchvision.datasets.CIFAR100(
        data_root, train=True, download=True,
        transform=get_transforms(train=True))
    test_base  = torchvision.datasets.CIFAR100(
        data_root, train=False, download=True,
        transform=get_transforms(train=False))

    noisy_train = NoisyLabelDataset(train_base, p_noise=p_noise,
                                    noise_seed=noise_seed)
    # Clean train loader (true labels, no augmentation) for diagnostics
    clean_base  = torchvision.datasets.CIFAR100(
        data_root, train=True, download=False,
        transform=get_transforms(train=False))

    train_loader = DataLoader(noisy_train, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True)
    clean_loader = DataLoader(clean_base,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_base,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    return train_loader, clean_loader, test_loader
