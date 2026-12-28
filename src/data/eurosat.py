"""Partie II - Chargement et préparation du dataset EuroSAT (images satellite RGB 64x64).

Dataset : EuroSAT (Sentinel-2, 27 000 images RGB 64x64 réparties en 10 classes
d'occupation des sols), chargé via torchvision.datasets.EuroSAT.

Protocole anti-fuite :
    1. Split stratifié 70 % train / 15 % validation / 15 % test avec graine fixée.
    2. Moyenne et écart-type calculés PAR CANAL (R, G, B) EXCLUSIVEMENT sur le train,
       puis appliqués tels quels aux trois sous-ensembles.
    3. DataLoaders reproductibles (generator dédié) et optimisés GPU (pin_memory si CUDA).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class EuroSATSubset(Dataset):
    """Sous-ensemble EuroSAT appliquant une transformation dédiée (ex. normalisation train)."""

    def __init__(
        self,
        samples: list[tuple[str, int]],
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img_rgb = img.convert("RGB")
        return self.transform(img_rgb), label


@dataclass
class EuroSATData:
    """Conteneur des splits EuroSAT, statistiques RGB (train seul) et noms de classes."""
    train_samples: list[tuple[str, int]]
    val_samples: list[tuple[str, int]]
    test_samples: list[tuple[str, int]]
    mean_rgb: tuple[float, float, float]
    std_rgb: tuple[float, float, float]
    classes: list[str]
    transform: transforms.Compose

    @property
    def train_dataset(self) -> EuroSATSubset:
        return EuroSATSubset(self.train_samples, self.transform)

    @property
    def val_dataset(self) -> EuroSATSubset:
        return EuroSATSubset(self.val_samples, self.transform)

    @property
    def test_dataset(self) -> EuroSATSubset:
        return EuroSATSubset(self.test_samples, self.transform)


def _compute_rgb_stats(
    samples: list[tuple[str, int]],
    batch_size: int = 256,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Calcule la moyenne et l'écart-type par canal (R, G, B) sur le jeu d'entraînement seul."""
    ds = EuroSATSubset(samples, transforms.ToTensor())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    n_pixels = 0

    for xb, _ in loader:
        # xb : (B, 3, H, W) dans [0, 1]
        xb64 = xb.double()
        b, _, h, w = xb64.shape
        channel_sum += xb64.sum(dim=(0, 2, 3))
        channel_sq_sum += (xb64 ** 2).sum(dim=(0, 2, 3))
        n_pixels += b * h * w

    mean = channel_sum / n_pixels
    var = (channel_sq_sum / n_pixels) - mean ** 2
    std = torch.sqrt(torch.clamp(var, min=1e-12))
    return (
        tuple(round(float(v), 6) for v in mean),
        tuple(round(float(v), 6) for v in std),
    )


def prepare_eurosat(
    data_home: str = "data",
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> EuroSATData:
    """Télécharge EuroSAT, effectue un split stratifié 70/15/15 et normalise par canal RGB."""
    try:
        from torchvision.datasets import EuroSAT
    except ImportError as exc:
        raise ImportError(
            "Le package 'torchvision' est requis pour EuroSAT. "
            "Installe-le via : pip install torchvision"
        ) from exc

    base_ds = EuroSAT(root=data_home, download=True)
    all_samples: list[tuple[str, int]] = list(base_ds.samples)
    targets = np.array([label for _, label in all_samples], dtype=np.int64)
    indices = np.arange(len(all_samples))

    # Split stratifié en deux temps : 70 % train | 30 % reste -> 15 % val | 15 % test
    holdout = val_size + test_size
    idx_train, idx_tmp, y_train, y_tmp = train_test_split(
        indices, targets, test_size=holdout, stratify=targets, random_state=seed
    )
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=test_size / holdout, stratify=y_tmp, random_state=seed
    )

    train_samples = [all_samples[i] for i in idx_train]
    val_samples = [all_samples[i] for i in idx_val]
    test_samples = [all_samples[i] for i in idx_test]

    # Moyenne et écart-type (R, G, B) appris EXCLUSIVEMENT sur le train
    mean_rgb, std_rgb = _compute_rgb_stats(train_samples)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_rgb, std=std_rgb),
    ])

    return EuroSATData(
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        mean_rgb=mean_rgb,
        std_rgb=std_rgb,
        classes=list(base_ds.classes),
        transform=transform,
    )


def make_eurosat_loaders(
    data: EuroSATData,
    batch_size: int = 128,
    seed: int = 42,
    num_workers: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Construit les DataLoader train / val / test reproductibles et prêts pour GPU."""
    if num_workers is None:
        # Sur Linux/Colab, 2 workers accélèrent la lecture JPEG ; sur Windows, 0 évite l'overhead spawn
        num_workers = 0 if os.name == "nt" else 2
    pin = torch.cuda.is_available()

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        data.train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        data.val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        data.test_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader


def eurosat_class_table(data: EuroSATData) -> pd.DataFrame:
    """Effectifs et proportions par classe dans train, validation et test."""
    y_tr = np.array([y for _, y in data.train_samples])
    y_va = np.array([y for _, y in data.val_samples])
    y_te = np.array([y for _, y in data.test_samples])
    rows = []
    for c_idx, c_name in enumerate(data.classes):
        n_tr = int((y_tr == c_idx).sum())
        n_va = int((y_va == c_idx).sum())
        n_te = int((y_te == c_idx).sum())
        rows.append({
            "classe": c_name,
            "train": n_tr,
            "val": n_va,
            "test": n_te,
            "total": n_tr + n_va + n_te,
        })
    return pd.DataFrame(rows).set_index("classe")


def denormalize_rgb(
    tensor: torch.Tensor,
    mean_rgb: tuple[float, float, float],
    std_rgb: tuple[float, float, float],
) -> np.ndarray:
    """Convertit un tenseur normalisé (3, H, W) en image numpy (H, W, 3) dans [0, 1]."""
    mean = torch.tensor(mean_rgb, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(std_rgb, dtype=tensor.dtype).view(3, 1, 1)
    img = (tensor.detach().cpu() * std + mean).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def plot_eurosat_samples(
    data: EuroSATData,
    save_path: str | Path | None = None,
) -> None:
    """Affiche une grille 2x5 avec un exemple RGB par classe d'occupation des sols."""
    ds = data.train_dataset
    fig, axes = plt.subplots(2, 5, figsize=(11.5, 4.8))
    seen: dict[int, int] = {}
    for idx, (_, label) in enumerate(data.train_samples):
        if label not in seen:
            seen[label] = idx
        if len(seen) == len(data.classes):
            break

    for c_idx, ax in enumerate(axes.flat):
        img_t, _ = ds[seen[c_idx]]
        img_np = denormalize_rgb(img_t, data.mean_rgb, data.std_rgb)
        ax.imshow(img_np)
        ax.set_title(f"{c_idx}: {data.classes[c_idx]}", fontsize=8.5)
        ax.axis("off")

    fig.suptitle("EuroSAT (Sentinel-2, RGB 64×64) : un exemple par classe", fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()
