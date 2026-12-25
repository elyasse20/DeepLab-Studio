"""Partie II - Chargement et préparation du dataset Fashion-MNIST.

Protocole anti-fuite identique à la Partie I :
    1. Jeu officiel d'entraînement (60 000 images) découpé en split stratifié :
       Train (50 000) / Validation (10 000).
    2. Jeu officiel de test (10 000 images) conservé intact pour l'évaluation finale.
    3. Moyenne et écart-type calculés EXCLUSIVEMENT sur les 50 000 images de train,
       puis appliqués tels quels à train, validation et test.
    4. Même split et mêmes DataLoader utilisés pour le CNN et le MLP de comparaison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


@dataclass
class FashionData:
    """Conteneur des tenseurs Fashion-MNIST normalisés, forme (N, 1, 28, 28)."""
    X_train: torch.Tensor
    X_val: torch.Tensor
    X_test: torch.Tensor
    y_train: torch.Tensor
    y_val: torch.Tensor
    y_test: torch.Tensor
    mean_train: float
    std_train: float
    classes: list[str]


def prepare_fashion_mnist(
    data_home: str = "data",
    val_size: int = 10_000,
    seed: int = 42,
) -> FashionData:
    """Télécharge Fashion-MNIST, crée un split stratifié train/val et normalise sur le train seul."""
    try:
        from torchvision.datasets import FashionMNIST
    except ImportError as exc:
        raise ImportError(
            "Le package 'torchvision' est requis pour Fashion-MNIST. "
            "Installe-le via : pip install torchvision"
        ) from exc

    train_full = FashionMNIST(root=data_home, train=True, download=True)
    test_set = FashionMNIST(root=data_home, train=False, download=True)

    # Tenseurs bruts dans [0, 1], forme (N, 1, 28, 28)
    X_all = train_full.data.float().unsqueeze(1) / 255.0
    y_all = train_full.targets.long()
    X_test_raw = test_set.data.float().unsqueeze(1) / 255.0
    y_test = test_set.targets.long()

    # Split stratifié 50 000 train / 10 000 val
    idx = np.arange(len(y_all))
    idx_tr, idx_va = train_test_split(
        idx, test_size=val_size, stratify=y_all.numpy(), random_state=seed
    )

    X_tr_raw, y_tr = X_all[idx_tr], y_all[idx_tr]
    X_va_raw, y_va = X_all[idx_va], y_all[idx_va]

    # Statistiques apprises EXCLUSIVEMENT sur le train
    mean_tr = float(X_tr_raw.mean().item())
    std_tr = float(X_tr_raw.std().item())

    X_tr = (X_tr_raw - mean_tr) / std_tr
    X_va = (X_va_raw - mean_tr) / std_tr
    X_te = (X_test_raw - mean_tr) / std_tr

    return FashionData(
        X_train=X_tr, X_val=X_va, X_test=X_te,
        y_train=y_tr, y_val=y_va, y_test=y_test,
        mean_train=mean_tr, std_train=std_tr,
        classes=list(FASHION_CLASSES),
    )


def make_fashion_loaders(
    data: FashionData,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Construit les DataLoader train / val / test reproductibles."""
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(data.X_train, data.y_train),
        batch_size=batch_size, shuffle=True, generator=g,
    )
    val_loader = DataLoader(
        TensorDataset(data.X_val, data.y_val),
        batch_size=512, shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(data.X_test, data.y_test),
        batch_size=512, shuffle=False,
    )
    return train_loader, val_loader, test_loader


def fashion_class_table(data: FashionData) -> pd.DataFrame:
    """Effectifs par classe dans train, validation et test."""
    rows = []
    for c_idx, c_name in enumerate(data.classes):
        rows.append({
            "classe": c_name,
            "train": int((data.y_train == c_idx).sum()),
            "val": int((data.y_val == c_idx).sum()),
            "test": int((data.y_test == c_idx).sum()),
        })
    return pd.DataFrame(rows).set_index("classe")
