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


def init_weights(model: nn.Module, strategy: str) -> None:
    """Initialise les couches nn.Linear d'un modèle selon la stratégie demandée.

    Stratégies supportées :
    - 'constante_0'     : W = 0.0, b = 0.0 (symétrie morte : gradients nuls sur les couches cachées)
    - 'constante_0.1'   : W = 0.1, b = 0.0 (symétrie active : poids non nuls mais lignes identiques)
    - 'gaussienne_1.0'  : W ~ N(0, 1^2), b = 0.0 (variance trop élevée -> logits extrêmes)
    - 'gaussienne_0.01' : W ~ N(0, 0.01^2), b = 0.0 (petite variance -> brise la symétrie)
    - 'xavier_uniform'  : W ~ U(-sqrt(6/(d_in+d_out)), +sqrt(6/(d_in+d_out))), b = 0.0
    """
    for m in model.modules():
        if not isinstance(m, nn.Linear):
            continue
        if strategy == "constante_0":
            nn.init.constant_(m.weight, 0.0)
        elif strategy == "constante_0.1":
            nn.init.constant_(m.weight, 0.1)
        elif strategy == "gaussienne_1.0":
            nn.init.normal_(m.weight, mean=0.0, std=1.0)
        elif strategy == "gaussienne_0.01":
            nn.init.normal_(m.weight, mean=0.0, std=0.01)
        elif strategy == "xavier_uniform":
            nn.init.xavier_uniform_(m.weight)
        else:
            raise ValueError(f"Stratégie d'initialisation inconnue : {strategy}")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def measure_layer_symmetry(weight: torch.Tensor) -> dict[str, float | int]:
    """Quantifie la brisure de symétrie entre les neurones d'une couche Linear.

    Pour W de forme (d_out, d_in) :
    - inter_row_std : moyenne sur les colonnes de l'écart-type entre lignes (neurones).
      Vaut strictement 0.0 si tous les neurones ont exactement les mêmes poids.
    - rank : rang numérique de la matrice W (<= 1 si toutes les lignes sont identiques).
    """
    w = weight.detach().cpu().float()
    inter_row_std = float(w.std(dim=0, unbiased=False).mean().item())
    rank = int(torch.linalg.matrix_rank(w, atol=1e-5).item())
    return {"inter_row_std": round(inter_row_std, 6), "rank": rank}

