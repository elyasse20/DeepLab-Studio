"""Partie I - Architectures MLP pour données tabulaires (Adult Income).

Deux implémentations strictement équivalentes d'un MLP :
    1. build_mlp_sequential() : assemblage déclaratif via nn.Sequential.
    2. TabularMLP(nn.Module)  : classe personnalisée avec couches nommées et
                                contrôle explicite de forward().

Architecture par défaut :
    in_features -> 128 (ReLU, Dropout) -> 64 (ReLU, Dropout) -> 1 (logit)

Note sur la sortie :
    Le modèle renvoie un logit brut (sans Sigmoïde), destiné à nn.BCEWithLogitsLoss
    qui combine Sigmoïde + Log + BCE via le trick log-sum-exp (stabilité numérique).
"""

from __future__ import annotations

import pandas as pd
import torch
import torch.nn as nn


def build_mlp_sequential(
    in_features: int,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
) -> nn.Sequential:
    """Construit un MLP via nn.Sequential.

    Avantage : concis pour un graphe strictement linéaire (chaîne sans branchement).
    Limite   : impossible d'exprimer des connexions résiduelles, des entrées multiples
               ou une logique conditionnelle dans forward() ; les clés du state_dict
               sont des indices numériques ('0.weight', '3.weight', ...).
    """
    layers: list[nn.Module] = []
    prev_dim = in_features
    for h_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, h_dim))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        prev_dim = h_dim
    # Couche de sortie : 1 logit (classification binaire)
    layers.append(nn.Linear(prev_dim, 1))
    return nn.Sequential(*layers)


class TabularMLP(nn.Module):
    """MLP implémenté par sous-classement explicite de nn.Module.

    Avantages :
    - Nommage sémantique des couches ('fc1.weight', 'fc2.weight', 'out.weight'),
      facilitant l'inspection, le gel sélectif de couches et la lecture du state_dict.
    - Contrôle complet du flux de données dans forward() (ex. renvoi optionnel des
      représentations intermédiaires, connexions résiduelles, etc.).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, int] = (128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.fc1 = nn.Linear(in_features, h1)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=dropout)

        self.fc2 = nn.Linear(h1, h2)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(p=dropout)

        self.out = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Propagation avant : retourne un tenseur de logits de forme (batch_size, 1)."""
        x = self.drop1(self.act1(self.fc1(x)))
        x = self.drop2(self.act2(self.fc2(x)))
        return self.out(x)


def summarize_parameters(model: nn.Module) -> pd.DataFrame:
    """Construit un tableau récapitulatif de model.named_parameters()."""
    rows = []
    for name, param in model.named_parameters():
        rows.append({
            "nom": name,
            "forme": tuple(param.shape),
            "nb_params": param.numel(),
            "requires_grad": param.requires_grad,
            "dtype": str(param.dtype).replace("torch.", ""),
            "device": str(param.device),
            "moyenne": round(float(param.detach().mean()), 5),
            "ecart_type": (
                0.0 if param.numel() <= 1 else round(float(param.detach().std()), 5)
            ),
        })
    return pd.DataFrame(rows)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Retourne (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
