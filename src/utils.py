"""Utilitaires transverses : reproductibilité (graines) et choix du device."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fixe toutes les sources d'aléa utilisées dans le projet.

    - random      : module standard Python (mélanges éventuels)
    - numpy       : utilisé par scikit-learn (split) et pandas
    - torch       : initialisation des poids, dropout, mélange des DataLoader
    - cuda        : générateurs propres à chaque GPU
    deterministic=True force cuDNN à choisir des algorithmes déterministes
    (un peu plus lent sur GPU, mais résultats reproductibles).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)            # graine CPU (et GPU courant)
    torch.cuda.manual_seed_all(seed)   # graine de tous les GPU (sans effet si pas de GPU)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Retourne le meilleur device disponible : GPU NVIDIA (cuda), Apple (mps), sinon CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """Description lisible du device (utile pour le rapport : matériel utilisé)."""
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return device.type
